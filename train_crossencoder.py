"""
train_crossencoder.py —— cross-encoder/ms-marco-MiniLM-L-12-v2 重排器微调

目标：学习对 (query, passage) 二元对打分，分数越高相关性越强

训练样本构造（二分类 0/1）：
  正例：train.txt 中标注的 positive_pids
  负例：
    a) BM25 候选里的非正样本（hard negative，最关键）
    b) 全局 corpus 随机采样（easy negative，比例可配）

损失：BinaryCrossEntropyLoss（CrossEncoder 内置）
评估：每个 query 取 retriever topN 候选，重排后算 Recall@10 / MRR@10

用法：
  python train_crossencoder.py --data-dir data --out-dir models/finetuned_msmarco_minilm
"""

from __future__ import annotations

import argparse
import os
import random
from typing import List, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset
from tqdm import tqdm

from data_utils import load_corpus, load_train_or_test


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", default="data")
    p.add_argument("--corpus", default=None)
    p.add_argument("--train-file", default=None)
    p.add_argument("--base-model", default="cross-encoder/ms-marco-MiniLM-L-12-v2")
    p.add_argument("--out-dir", default="models/finetuned_msmarco_minilm")
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--warmup-ratio", type=float, default=0.1)
    p.add_argument("--neg-per-pos", type=int, default=4,
                   help="每个正例配多少个负例（hard+easy 混合）")
    p.add_argument("--easy-neg-ratio", type=float, default=0.25,
                   help="负例中 easy negative 的比例，剩下的是 hard negative")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


class PairDataset(Dataset):
    """输出 (query, passage, label)"""

    def __init__(self, corpus, samples, neg_per_pos: int, easy_neg_ratio: float, seed: int):
        self.corpus = corpus
        self.rng = random.Random(seed)
        self.pairs: List[Tuple[str, str, int]] = []
        self._build(samples, neg_per_pos, easy_neg_ratio)

    def _build(self, samples, neg_per_pos, easy_neg_ratio):
        for s in tqdm(samples, desc="构造 cross-encoder pairs"):
            if not s.positive_pids:
                continue
            for pos_pid in s.positive_pids:
                if pos_pid not in self.corpus:
                    continue
                # 正例
                self.pairs.append((s.query, self.corpus[pos_pid].text, 1))

                # 负例
                n_hard = max(1, int(neg_per_pos * (1 - easy_neg_ratio)))
                n_easy = neg_per_pos - n_hard

                bm25_negs = [
                    pid for pid in s.bm25_candidates
                    if pid not in s.positive_pids and pid in self.corpus
                ]
                self.rng.shuffle(bm25_negs)
                hard_neg_pids = bm25_negs[:n_hard]

                if n_easy > 0:
                    all_pids = list(self.corpus.keys())
                    exclude = set(s.positive_pids) | set(s.bm25_candidates)
                    pool = [p for p in all_pids if p not in exclude]
                    self.rng.shuffle(pool)
                    hard_neg_pids += pool[:n_easy]

                for pid in hard_neg_pids:
                    self.pairs.append((s.query, self.corpus[pid].text, 0))

        # Shuffle
        self.rng.shuffle(self.pairs)
        print(f"  -> 正例 {sum(1 for *_, l in self.pairs if l == 1)}  "
              f"负例 {sum(1 for *_, l in self.pairs if l == 0)}")

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        q, p, l = self.pairs[idx]
        return q, p, torch.tensor(l, dtype=torch.float32)


def main():
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    os.makedirs(args.out_dir, exist_ok=True)

    corpus_path = args.corpus or os.path.join(args.data_dir, "corpus.txt")
    train_path  = args.train_file or os.path.join(args.data_dir, "train.txt")
    print(f"[train_crossencoder] corpus: {corpus_path}")
    corpus = load_corpus(corpus_path)
    samples = load_train_or_test(train_path, has_label=True)
    print(f"[train_crossencoder] train queries: {len(samples)}")

    ds = PairDataset(corpus, samples, args.neg_per_pos, args.easy_neg_ratio, args.seed)

    # sentence-transformers CrossEncoder Trainer API 训练（记录每步 loss 供报告画曲线）
    from datasets import Dataset as HFDataset
    from sentence_transformers import CrossEncoder
    from sentence_transformers.cross_encoder import (
        CrossEncoderTrainer,
        CrossEncoderTrainingArguments,
    )

    model = CrossEncoder(args.base_model, num_labels=1)

    train_dataset = HFDataset.from_dict({
        "sentence1": [q for q, p, l in ds.pairs],
        "sentence2": [p for q, p, l in ds.pairs],
        "label":     [float(l) for q, p, l in ds.pairs],
    })

    targs = CrossEncoderTrainingArguments(
        output_dir=args.out_dir,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        learning_rate=args.lr,
        warmup_ratio=args.warmup_ratio,
        logging_steps=1,
        save_strategy="no",
        report_to=[],
        seed=args.seed,
    )

    # num_labels=1 时 Trainer 默认使用 BinaryCrossEntropyLoss（接收 features dict，正确封装）
    trainer = CrossEncoderTrainer(
        model=model,
        args=targs,
        train_dataset=train_dataset,
    )
    trainer.train()
    model.save(args.out_dir)

    import json
    loss_log = [
        {"step": h["step"], "epoch": h.get("epoch"), "loss": h["loss"]}
        for h in trainer.state.log_history if "loss" in h
    ]
    with open(os.path.join(args.out_dir, "loss_log.json"), "w", encoding="utf-8") as f:
        json.dump(loss_log, f, ensure_ascii=False, indent=2)
    with open(os.path.join(args.out_dir, "train_args.json"), "w", encoding="utf-8") as f:
        json.dump(vars(args), f, ensure_ascii=False, indent=2)

    print(f"[train_crossencoder] loss 采样点: {len(loss_log)}")
    print(f"[train_crossencoder] ✅ 训练完成，权重在 {args.out_dir}")


if __name__ == "__main__":
    main()
