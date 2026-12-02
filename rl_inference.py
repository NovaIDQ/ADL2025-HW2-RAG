"""
rl_inference.py —— Bonus 配套推理脚本：用 RL 策略动态选择 top-M 后走完整 RAG 流水线

与 inference_batch.py 流程一致，唯一区别：
  cross-encoder 重排后不取固定 top-k，而是由 PPO 策略根据状态特征动态决定 M。

用法：
  python rl_inference.py --llm-model <path_or_repo> --output results_rl.jsonl
"""

from __future__ import annotations

import argparse
import json
import os
from typing import List

import faiss
import numpy as np
from tqdm import tqdm

from data_utils import PassageDB, load_corpus, load_train_or_test, mrr_at_k, recall_at_k
from utils import build_answer_prompt, parse_llm_answer
from inference_batch import (
    biencoder_search,
    bm25_candidates,
    llm_generate,
    load_biencoder,
    load_crossencoder,
    load_llm,
    merge_candidates,
)

MAX_M = 10


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", default="data")
    p.add_argument("--test-file", default=None)
    p.add_argument("--models-dir", default="models")
    p.add_argument("--biencoder", default="models/finetuned_e5_small")
    p.add_argument("--crossencoder", default="models/finetuned_msmarco_minilm")
    p.add_argument("--rl-policy", default="models/rl_topm/ppo_topm.zip")
    p.add_argument("--llm-model", required=True)
    p.add_argument("--output", default="results_rl.jsonl")
    p.add_argument("--device", default=None)
    return p.parse_args()


def main():
    args = parse_args()
    import torch
    from stable_baselines3 import PPO

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    policy = PPO.load(args.rl_policy)

    test_path = args.test_file or os.path.join(args.data_dir, "test_open.txt")
    samples = load_train_or_test(test_path, has_label=True)
    faiss_idx = faiss.read_index(os.path.join(args.models_dir, "corpus_e5.faiss.index"))
    db = PassageDB(os.path.join(args.models_dir, "corpus.sqlite3"))
    with open(os.path.join(args.models_dir, "id_map.json"), "r", encoding="utf-8") as f:
        pids: List[str] = json.load(f)

    bienc = load_biencoder(args.biencoder, device)
    crossenc = load_crossencoder(args.crossencoder)
    tokenizer, llm = load_llm(args.llm_model, device)

    out_f = open(args.output, "w", encoding="utf-8")
    all_rec, all_mrr, ms = [], [], []

    for sample in tqdm(samples, desc="RL 推理"):
        vec_pids, vec_scores = biencoder_search(bienc, faiss_idx, pids, sample.query, 30)
        bm25_pids = bm25_candidates(sample, 20)
        merged = merge_candidates(vec_pids, bm25_pids, 40)

        pairs = [[sample.query, db.get_text(pid) or ""] for pid in merged]
        ce_scores = crossenc.predict(pairs, show_progress_bar=False)
        ranked = sorted(zip(ce_scores, merged), key=lambda x: x[0], reverse=True)

        # 构造 RL 状态（与 train_rl_topm.build_env_cache 完全一致）
        top10 = [float(x[0]) for x in ranked[:MAX_M]]
        top10 += [top10[-1] if top10 else 0.0] * (MAX_M - len(top10))
        vec_top1 = float(vec_scores[0]) if vec_scores else 0.0
        bm25_top1 = bm25_pids[0] if bm25_pids else None
        inv_rank = 1.0 / (vec_pids.index(bm25_top1) + 1) if bm25_top1 in vec_pids else 0.0
        state = np.array(
            top10 + [vec_top1, top10[0] - top10[-1] if top10 else 0.0,
                     len(merged) / 40.0, inv_rank, 0.0],
            dtype=np.float32,
        )

        m = int(policy.predict(state, deterministic=True)[0]) + 1
        ms.append(m)

        final_pids = [pid for _, pid in ranked[:m]]
        final_texts = [db.get_text(pid) or "" for pid in final_pids]

        prompt = build_answer_prompt(sample.query, list(enumerate(final_texts)))
        raw = llm_generate(tokenizer, llm, prompt)
        answer = parse_llm_answer(raw, context_passages=final_texts)

        rec = recall_at_k(final_pids, sample.positive_pids, 10) if sample.positive_pids else None
        mr = mrr_at_k(final_pids, sample.positive_pids, 10) if sample.positive_pids else None
        if rec is not None:
            all_rec.append(rec)
            all_mrr.append(mr)

        out_f.write(json.dumps({
            "qid": sample.qid, "query": sample.query, "chosen_m": m,
            "retrieved_pids": final_pids, "raw_llm": raw,
            "pred_answer": answer, "recall@10": rec, "mrr@10": mr,
        }, ensure_ascii=False) + "\n")

    out_f.close()
    print(f"\n平均选择 M = {np.mean(ms):.2f}（分布: {dict(zip(*np.unique(ms, return_counts=True)))}）")
    if all_rec:
        print(f"Recall@10 = {np.mean(all_rec):.4f}  MRR@10 = {np.mean(all_mrr):.4f}")
    print(f"结果已写到 {args.output}")


if __name__ == "__main__":
    main()
