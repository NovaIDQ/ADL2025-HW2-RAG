"""
evaluate_retrieval.py —— 离线评估检索 / 重排指标

用 train.txt 自带的 positive_pids 做监督信号，单独算：
  - 只跑 bi-encoder（无重排）  -> Recall@10, MRR@10
  - bi-encoder + cross-encoder  -> 再算一遍，对比重排带来的提升
  - 只用 BM25 候选              -> 作为 baseline

这是阶段2、阶段3里"单独离线验证"的主脚本。
"""

from __future__ import annotations

import argparse
import json
import os
from typing import List

import faiss
import numpy as np
from tqdm import tqdm

from data_utils import load_corpus, load_train_or_test, mrr_at_k, recall_at_k
from sentence_transformers import SentenceTransformer


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", default="data")
    p.add_argument("--models-dir", default="models")
    p.add_argument("--biencoder-ckpt", default=None)
    p.add_argument("--crossencoder-ckpt", default=None,
                   help="不传则只评估 bi-encoder")
    p.add_argument("--retrieve-top-n", type=int, default=30)
    p.add_argument("--bm25-top-n", type=int, default=20)
    p.add_argument("--merge-top-n", type=int, default=40)
    p.add_argument("--rerank-top-k", type=int, default=10)
    p.add_argument("--device", default=None)
    p.add_argument("--out-json", default=None, help="把指标汇总写到 JSON 文件")
    return p.parse_args()


def main():
    args = parse_args()
    import torch
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[eval] device = {device}")

    # 数据
    samples = load_train_or_test(os.path.join(args.data_dir, "train.txt"), has_label=True)
    corpus = load_corpus(os.path.join(args.data_dir, "corpus.txt"))
    with open(os.path.join(args.models_dir, "id_map.json"), "r", encoding="utf-8") as f:
        pids: List[str] = json.load(f)
    faiss_idx = faiss.read_index(os.path.join(args.models_dir, "corpus_e5.faiss.index"))

    # bi-encoder
    ckpt = args.biencoder_ckpt
    if not ckpt:
        with open(os.path.join(args.models_dir, "config.json"), "r") as f:
            ckpt = json.load(f)["biencoder"]
    bienc = SentenceTransformer(ckpt, device=device)

    # cross-encoder（可选）—— 支持本地路径和 HuggingFace repo id
    crossenc = None
    if args.crossencoder_ckpt:
        from sentence_transformers import CrossEncoder
        print(f"[eval] 加载 cross-encoder: {args.crossencoder_ckpt}")
        crossenc = CrossEncoder(args.crossencoder_ckpt)

    metrics = {
        "bienc_only": {"recall@10": [], "mrr@10": []},
        "bienc_plus_rerank": {"recall@10": [], "mrr@10": []},
        "bm25_only": {"recall@10": [], "mrr@10": []},
    }

    for s in tqdm(samples, desc="评估检索"):
        if not s.positive_pids:
            continue

        # bi-encoder 检索
        q_emb = bienc.encode(
            [f"query: {s.query}"], normalize_embeddings=True,
            convert_to_numpy=True, show_progress_bar=False,
        ).astype(np.float32)
        _, ids = faiss_idx.search(q_emb, args.retrieve_top_n)
        vec_pids = [pids[i] for i in ids[0] if i >= 0]

        # 融合 BM25
        bm25_pids = s.bm25_candidates[:args.bm25_top_n]
        score = {}
        for i, pid in enumerate(vec_pids):
            score[pid] = score.get(pid, 0) + 1.0 / (i + 1)
        for i, pid in enumerate(bm25_pids):
            score[pid] = score.get(pid, 0) + 0.8 / (i + 1)
        merged = sorted(score.keys(), key=lambda p: score[p], reverse=True)[:args.merge_top_n]

        # 1) bienc_only 指标（只看纯向量检索的 top10）
        rec = recall_at_k(vec_pids, s.positive_pids, 10)
        mr  = mrr_at_k(vec_pids, s.positive_pids, 10)
        metrics["bienc_only"]["recall@10"].append(rec)
        metrics["bienc_only"]["mrr@10"].append(mr)

        # 2) BM25 only baseline
        rec = recall_at_k(bm25_pids, s.positive_pids, 10)
        mr  = mrr_at_k(bm25_pids, s.positive_pids, 10)
        metrics["bm25_only"]["recall@10"].append(rec)
        metrics["bm25_only"]["mrr@10"].append(mr)

        # 3) cross-encoder 重排
        if crossenc is not None:
            pairs = [[s.query, corpus[pid].text] for pid in merged]
            scores = crossenc.predict(pairs, show_progress_bar=False)
            ranked = sorted(zip(scores, merged), reverse=True)
            reranked = [pid for _, pid in ranked[:args.rerank_top_k]]
            rec = recall_at_k(reranked, s.positive_pids, 10)
            mr  = mrr_at_k(reranked, s.positive_pids, 10)
            metrics["bienc_plus_rerank"]["recall@10"].append(rec)
            metrics["bienc_plus_rerank"]["mrr@10"].append(mr)

    print("\n===== 离线检索评估 =====")
    header = f"{'方案':<20s} {'Recall@10':>10s} {'MRR@10':>10s} {'N':>6s}"
    print(header)
    print("-" * len(header))
    summary = {}
    for name, m in metrics.items():
        if not m["recall@10"]:
            continue
        r = float(np.mean(m["recall@10"]))
        mr = float(np.mean(m["mrr@10"]))
        print(f"{name:<20s} {r:>10.4f} {mr:>10.4f} {len(m['recall@10']):>6d}")
        summary[name] = {
            "recall@10": round(r, 4), "mrr@10": round(mr, 4), "n": len(m["recall@10"]),
            "per_query_recall@10": [round(x, 4) for x in m["recall@10"]],
            "per_query_mrr@10": [round(x, 4) for x in m["mrr@10"]],
        }

    if args.out_json:
        with open(args.out_json, "w", encoding="utf-8") as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)
        print(f"[eval] 指标已写入 {args.out_json}")


if __name__ == "__main__":
    main()
