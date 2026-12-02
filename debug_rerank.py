"""debug_rerank.py —— 分析为什么 cross-encoder 重排指标暴跌"""
import json, os, faiss
import numpy as np
from sentence_transformers import SentenceTransformer, CrossEncoder

def load_train(path):
    out = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip(): continue
            parts = line.strip().split("\t")
            qid, query = parts[0], parts[1]
            pos = [p for p in parts[2].split(",") if p] if len(parts) >= 3 else []
            bm25 = [p for p in parts[3].split(",") if p] if len(parts) >= 4 else []
            out.append((qid, query, pos, bm25))
    return out

def load_corpus(path):
    c = {}
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip(): continue
            pid, text = line.strip().split("\t", 1)
            c[pid] = text
    return c

corpus = load_corpus("data/corpus.txt")
samples = load_train("data/train.txt")
with open("models/id_map.json", "r") as f:
    pids = json.load(f)

bienc = SentenceTransformer("models/finetuned_e5_small", device="cuda")
crossenc = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-12-v2", device="cpu")
idx = faiss.read_index("models/corpus_e5.faiss.index")

for qid, query, pos, bm25_cands in samples:
    if not pos:
        continue
    # 向量检索
    qe = bienc.encode([f"query: {query}"], normalize_embeddings=True, convert_to_numpy=True).astype(np.float32)
    _, ids = idx.search(qe, 10)
    vec_pids = [pids[i] for i in ids[0] if i >= 0]

    # 融合
    score = {}
    for i, p in enumerate(vec_pids):
        score[p] = score.get(p, 0) + 1.0/(i+1)
    for i, p in enumerate(bm25_cands):
        score[p] = score.get(p, 0) + 0.8/(i+1)
    merged = sorted(score.keys(), key=lambda p: score[p], reverse=True)[:10]

    # cross-encoder 打分
    pairs = [[query, corpus[p]] for p in merged]
    scores = crossenc.predict(pairs, show_progress_bar=False)
    reranked = sorted(zip(scores, merged), reverse=True)

    print(f"\n===== {qid}: {query} =====")
    print(f"正样本: {pos}")
    print(f"  bienc top10: {vec_pids}")
    print(f"  merged top10: {merged}")
    print(f"  reranked top10 (score, pid): ")
    for s, p in reranked:
        marker = " <<< POS" if p in pos else ""
        print(f"    {s:7.2f}  {p}{marker}")
