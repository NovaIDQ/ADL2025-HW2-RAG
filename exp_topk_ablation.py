"""
exp_topk_ablation.py —— Q3 分析实验：送入 LLM 的段落数 top-K 消融

对 rerank-top-k ∈ {1,3,5,8,10} 在 train.txt 上计算 Recall@10 / MRR@10，
观察"给 LLM 多少段落"对检索侧指标的影响（K 越小噪声越少，但可能漏掉正样本）。

结果写 experiments/topk_ablation.json
"""

from __future__ import annotations

import json
import os
from typing import List

import faiss
import numpy as np
from tqdm import tqdm

from data_utils import load_corpus, load_train_or_test, mrr_at_k, recall_at_k
from sentence_transformers import CrossEncoder, SentenceTransformer

TOPK_LIST = [1, 3, 5, 8, 10]


def main():
    import argparse
    import torch

    ap = argparse.ArgumentParser()
    ap.add_argument("--ranking", default="finetuned",
                    choices=["finetuned", "base", "bm25"],
                    help="finetuned=微调重排器; base=原版ms-marco; bm25=仅BM25排序")
    ap.add_argument("--out", default="experiments/topk_ablation.json")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"

    samples = load_train_or_test("data/train.txt", has_label=True)
    corpus = load_corpus("data/corpus.txt")
    with open("models/id_map.json", "r", encoding="utf-8") as f:
        pids: List[str] = json.load(f)
    faiss_idx = faiss.read_index("models/corpus_e5.faiss.index")

    bienc = SentenceTransformer("models/finetuned_e5_small", device=device)
    crossenc = None
    if args.ranking == "finetuned":
        crossenc = CrossEncoder("models/finetuned_msmarco_minilm")
    elif args.ranking == "base":
        crossenc = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-12-v2")

    sweep = {k: {"recall@10": [], "mrr@10": []} for k in TOPK_LIST}

    for s in tqdm(samples, desc="topK 消融"):
        if not s.positive_pids:
            continue
        q_emb = bienc.encode([f"query: {s.query}"], normalize_embeddings=True,
                             convert_to_numpy=True, show_progress_bar=False).astype(np.float32)
        _, ids = faiss_idx.search(q_emb, 30)
        vec_pids = [pids[i] for i in ids[0] if i >= 0]

        bm25_pids = s.bm25_candidates[:20]
        score = {}
        for i, pid in enumerate(vec_pids):
            score[pid] = score.get(pid, 0) + 1.0 / (i + 1)
        for i, pid in enumerate(bm25_pids):
            score[pid] = score.get(pid, 0) + 0.8 / (i + 1)
        merged = sorted(score.keys(), key=lambda p: score[p], reverse=True)[:40]

        pairs = [[s.query, corpus[pid].text] for pid in merged]
        if crossenc is not None:
            scores = crossenc.predict(pairs, show_progress_bar=False)
            ranked = [pid for _, pid in sorted(zip(scores, merged), reverse=True)]
        else:
            # 纯 BM25 排序：按训练文件里给出的候选顺序（本身就是 BM25 top-n）
            ranked = sorted(merged, key=lambda p: bm25_pids.index(p) if p in bm25_pids else 999)

        for k in TOPK_LIST:
            topk = ranked[:k]
            sweep[k]["recall@10"].append(recall_at_k(topk, s.positive_pids, 10))
            sweep[k]["mrr@10"].append(mrr_at_k(topk, s.positive_pids, 10))

    out = {
        str(k): {"recall@10": round(float(np.mean(v["recall@10"])), 4),
                 "mrr@10": round(float(np.mean(v["mrr@10"])), 4),
                 "n": len(v["recall@10"])}
        for k, v in sweep.items() if v["recall@10"]
    }
    os.makedirs("experiments", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
