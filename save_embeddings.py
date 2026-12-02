"""
save_embeddings.py —— 向量化 corpus，构建 FAISS + sqlite

两种运行模式：
  a) 从零编码：python save_embeddings.py --corpus data/corpus.txt --out-dir models
  b) 加载微调后的检索器权重：加 --biencoder-ckpt models/finetuned_e5_small

输出（写到 models/）：
  corpus_e5.faiss.index  —— FAISS 向量索引（IndexFlatIP，内积≈余弦相似度，向量已归一化）
  corpus.sqlite3         —— sqlite 段落库（pid -> text）
  id_map.json            —— FAISS 行号 -> pid 的映射列表
  config.json            —— 记录所用模型名、向量维度等元信息
"""

from __future__ import annotations

import argparse
import json
import os
import time
from typing import List

import numpy as np

from data_utils import build_sqlite, load_corpus


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--corpus", default="data/corpus.txt")
    p.add_argument("--out-dir", default="models")
    p.add_argument("--biencoder-ckpt", default=None,
                   help="微调后的检索器目录；不传则用官方 intfloat/multilingual-e5-small")
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--device", default=None, help="cuda / cpu / auto")
    return p.parse_args()


def infer_device(arg: str | None) -> str:
    if arg:
        return arg
    try:
        import torch
        return "cuda" if torch.cuda.is_available() else "cpu"
    except Exception:
        return "cpu"


def encode_passages(model, passages: List[str], batch_size: int, device: str) -> np.ndarray:
    """用 sentence-transformers 模型编码段落，返回 L2 归一化后的向量矩阵"""
    # E5 系列在推理时要求加前缀 "passage: "
    prefixed = [f"passage: {t}" for t in passages]
    emb = model.encode(
        prefixed,
        batch_size=batch_size,
        show_progress_bar=True,
        convert_to_numpy=True,
        device=device,
        normalize_embeddings=True,  # sentence-transformers 内置 L2 归一化
    )
    return emb.astype(np.float32)


def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    device = infer_device(args.device)
    print(f"[save_embeddings] device = {device}")

    # 1. 加载检索器
    from sentence_transformers import SentenceTransformer

    ckpt = args.biencoder_ckpt or "intfloat/multilingual-e5-small"
    print(f"[save_embeddings] 加载检索器: {ckpt}")
    model = SentenceTransformer(ckpt, device=device)

    # 2. 读取 corpus
    print(f"[save_embeddings] 读取 {args.corpus} ...")
    corpus = load_corpus(args.corpus)
    pids = list(corpus.keys())
    texts = [corpus[p].text for p in pids]
    print(f"[save_embeddings] 段落数: {len(pids)}")

    # 3. 编码
    t0 = time.time()
    embeddings = encode_passages(model, texts, args.batch_size, device)
    dim = embeddings.shape[1]
    print(f"[save_embeddings] 编码完成，shape={embeddings.shape}，耗时 {time.time() - t0:.1f}s")

    # 4. 写 sqlite
    sqlite_path = os.path.join(args.out_dir, "corpus.sqlite3")
    print(f"[save_embeddings] 写 sqlite -> {sqlite_path}")
    build_sqlite(corpus, sqlite_path)

    # 5. 写 FAISS
    import faiss
    faiss_path = os.path.join(args.out_dir, "corpus_e5.faiss.index")
    print(f"[save_embeddings] 构建 FAISS IndexFlatIP(d={dim}) -> {faiss_path}")
    idx = faiss.IndexFlatIP(dim)
    idx.add(embeddings)
    faiss.write_index(idx, faiss_path)

    # 6. 写映射表 & 配置
    id_map_path = os.path.join(args.out_dir, "id_map.json")
    with open(id_map_path, "w", encoding="utf-8") as f:
        json.dump(pids, f, ensure_ascii=False)

    config = {
        "biencoder": ckpt,
        "dim": int(dim),
        "n_passages": len(pids),
        "normalize": True,
        "index_type": "IndexFlatIP",
    }
    with open(os.path.join(args.out_dir, "config.json"), "w", encoding="utf-8") as f:
        json.dump(config, f, ensure_ascii=False, indent=2)

    print("[save_embeddings] 完成 ✅")
    print(f"  -> {faiss_path}")
    print(f"  -> {sqlite_path}")
    print(f"  -> {id_map_path}")


if __name__ == "__main__":
    main()
