"""
inference_batch.py —— 推理流水线骨架

⚠ 作业要求：**测试阶段不可修改本文件**。你可以在本地自由调试；
  但提交版本一旦冻结，截止后禁止改动任何提交文件。
  所有可配置项（prompt、解析函数）都抽到 utils.py。

固定流程（每个 query）：
  1) 向量化 query（bi-encoder）
  2) FAISS 向量检索 + BM25 候选融合 -> topN
  3) cross-encoder 重排 -> topK
  4) 取 topK 段落原文，构造 prompt，调 Qwen3-1.7B
  5) utils.parse_llm_answer 解析输出
  6) 评估：Recall@10 / MRR@10 / 句子相似度

命令行：
  python inference_batch.py --data-dir data --models-dir models --output results.jsonl
"""

from __future__ import annotations

import argparse
import json
import os
from typing import List, Tuple

import faiss
import numpy as np
from tqdm import tqdm

from data_utils import (
    PassageDB,
    load_train_or_test,
    mrr_at_k,
    recall_at_k,
)
from utils import (
    build_answer_prompt,
    parse_llm_answer,
    sentence_similarity,
)


# ============================================================
# 参数
# ============================================================
def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", default="data")
    p.add_argument("--test-file", default=None, help="默认 data-dir/test_open.txt")
    p.add_argument("--models-dir", default="models")

    # 检索器 / 重排器 / LLM 路径
    p.add_argument("--biencoder", default=None,
                   help="默认从 models-dir/config.json 读；也可直接给路径")
    p.add_argument("--crossencoder", default=None)
    p.add_argument("--llm-model", default="Qwen/Qwen3-1.7B-Instruct",
                   help="提交环境若已预下载，改成本地路径")

    # 检索参数
    p.add_argument("--retrieve-top-n", type=int, default=30,
                   help="bi-encoder 从 FAISS 拉多少候选")
    p.add_argument("--bm25-top-n", type=int, default=20)
    p.add_argument("--merge-top-n", type=int, default=40,
                   help="BM25 + 向量融合后的候选数")
    p.add_argument("--rerank-top-k", type=int, default=8,
                   help="cross-encoder 重排后送入 LLM 的段落数")

    p.add_argument("--device", default=None)
    p.add_argument("--output", default="results.jsonl")
    return p.parse_args()


# ============================================================
# 懒加载模型（函数级，避免 import 阶段就吃显存）
# ============================================================
def load_biencoder(path: str, device: str):
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(path, device=device)


def load_crossencoder(path: str):
    from sentence_transformers import CrossEncoder
    return CrossEncoder(path)


def load_llm(model_name_or_path: str, device: str):
    """返回 (tokenizer, model)，生成用 HuggingFace pipeline 或原始模型"""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    tokenizer = AutoTokenizer.from_pretrained(model_name_or_path, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_name_or_path,
        torch_dtype=dtype,
        device_map="auto" if device == "cuda" else None,
        trust_remote_code=True,
    )
    model.eval()
    return tokenizer, model


def llm_generate(tokenizer, model, prompt: str, max_new_tokens: int = 64) -> str:
    import torch
    messages = [{"role": "user", "content": prompt}]
    text = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    inputs = tokenizer(text, return_tensors="pt").to(model.device)
    with torch.inference_mode():
        out = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            temperature=None,
            top_p=None,
        )
    gen = out[0][inputs["input_ids"].shape[1]:]
    return tokenizer.decode(gen, skip_special_tokens=True)


# ============================================================
# 检索 + 重排
# ============================================================
def biencoder_search(model, faiss_index, pids: List[str], query: str, top_n: int):
    q_emb = model.encode(
        [f"query: {query}"],
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=False,
    ).astype(np.float32)
    scores, ids = faiss_index.search(q_emb, top_n)
    retrieved = [pids[i] for i in ids[0] if i >= 0]
    return retrieved, scores[0].tolist()


def bm25_candidates(sample, top_n):
    """train/test 文件里已经给了 BM25 候选列表，直接截断取 topN"""
    return sample.bm25_candidates[:top_n]


def merge_candidates(vec_pids: List[str], bm25_pids: List[str], top_n: int) -> List[str]:
    """加权去重融合：向量位置靠前 + BM25 位置靠前，综合排序"""
    score = {}
    for i, pid in enumerate(vec_pids):
        score[pid] = score.get(pid, 0) + 1.0 / (i + 1)
    for i, pid in enumerate(bm25_pids):
        score[pid] = score.get(pid, 0) + 0.8 / (i + 1)
    ranked = sorted(score.keys(), key=lambda p: score[p], reverse=True)
    return ranked[:top_n]


def crossencoder_rerank(model, query: str, passages: List[Tuple[str, str]], top_k: int):
    """passages: [(pid, text), ...]"""
    pairs = [[query, text] for _, text in passages]
    scores = model.predict(pairs, show_progress_bar=False)
    # 按分数降序
    ranked = sorted(zip(scores, passages), key=lambda x: x[0], reverse=True)
    return [(pid, text) for _, (pid, text) in ranked[:top_k]]


# ============================================================
# 主流程
# ============================================================
def main():
    args = parse_args()

    # 设备
    import torch
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[inference] device = {device}")

    # 读 models-dir 的 config
    config_path = os.path.join(args.models_dir, "config.json")
    with open(config_path, "r", encoding="utf-8") as f:
        config = json.load(f)
    bienc_ckpt = args.biencoder or config.get("biencoder", "intfloat/multilingual-e5-small")

    # 加载数据
    test_path = args.test_file or os.path.join(args.data_dir, "test_open.txt")
    samples = load_train_or_test(test_path, has_label=True)  # test_open 若隐藏了标签，传 False
    print(f"[inference] queries: {len(samples)}")

    # FAISS + sqlite + id_map
    faiss_idx = faiss.read_index(os.path.join(args.models_dir, "corpus_e5.faiss.index"))
    db = PassageDB(os.path.join(args.models_dir, "corpus.sqlite3"))
    with open(os.path.join(args.models_dir, "id_map.json"), "r", encoding="utf-8") as f:
        pids: List[str] = json.load(f)

    # 加载模型（懒加载也行，这里提前加载一遍省时间）
    print(f"[inference] 加载 bi-encoder: {bienc_ckpt}")
    bienc = load_biencoder(bienc_ckpt, device)

    crossenc_ckpt = args.crossencoder
    crossenc = None
    if crossenc_ckpt and os.path.exists(crossenc_ckpt):
        print(f"[inference] 加载 cross-encoder: {crossenc_ckpt}")
        crossenc = load_crossencoder(crossenc_ckpt)

    print(f"[inference] 加载 LLM: {args.llm_model}")
    tokenizer, llm = load_llm(args.llm_model, device)

    # 逐条推理
    out_f = open(args.output, "w", encoding="utf-8")
    all_recall = []
    all_mrr = []
    all_sim = []

    for sample in tqdm(samples, desc="推理"):
        # 1) 向量检索
        vec_pids, _ = biencoder_search(bienc, faiss_idx, pids, sample.query, args.retrieve_top_n)

        # 2) BM25 候选
        bm25_pids = bm25_candidates(sample, args.bm25_top_n)

        # 3) 融合
        merged = merge_candidates(vec_pids, bm25_pids, args.merge_top_n)

        # 4) 重排
        if crossenc is not None:
            pid_text = [(pid, db.get_text(pid) or "") for pid in merged]
            reranked = crossencoder_rerank(crossenc, sample.query, pid_text, args.rerank_top_k)
            final_pids = [pid for pid, _ in reranked]
            final_passages_text = [text for _, text in reranked]
        else:
            final_pids = merged[:args.rerank_top_k]
            final_passages_text = [db.get_text(pid) or "" for pid in final_pids]

        # 5) Prompt + 生成
        #    parse_llm_answer 负责识别 CANNOTANSWER / 无法回答 / I cannot answer 等拒答输出
        prompt = build_answer_prompt(
            query=sample.query,
            passages=list(enumerate(final_passages_text)),
        )
        raw_answer = llm_generate(tokenizer, llm, prompt)
        answer = parse_llm_answer(raw_answer, context_passages=final_passages_text)

        # 6) 评估（若有正样本标签）
        rec = recall_at_k(final_pids, sample.positive_pids, k=10) if sample.positive_pids else None
        mr  = mrr_at_k(final_pids, sample.positive_pids, k=10)    if sample.positive_pids else None
        sim = None
        # 如果 qrels 提供了 gold answer，可以算相似度；这里留空等评估脚本处理

        if rec is not None:
            all_recall.append(rec)
            all_mrr.append(mr)

        out_f.write(json.dumps({
            "qid": sample.qid,
            "query": sample.query,
            "retrieved_pids": final_pids,
            "raw_llm": raw_answer,
            "pred_answer": answer,
            "recall@10": rec,
            "mrr@10": mr,
        }, ensure_ascii=False) + "\n")

    out_f.close()

    if all_recall:
        print(f"\n===== 检索指标 =====")
        print(f"Recall@10 = {np.mean(all_recall):.4f}")
        print(f"MRR@10    = {np.mean(all_mrr):.4f}")
    print(f"\n结果已写到 {args.output}")


if __name__ == "__main__":
    main()
