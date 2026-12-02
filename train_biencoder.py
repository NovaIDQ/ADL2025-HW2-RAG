"""
train_biencoder.py —— intfloat/multilingual-e5-small 对比学习微调

目标：拉近 query 与正样本 passage 的余弦相似度，推开负样本

训练样本构造：
  对 train.txt 每个 query：
    - 正样本：positive_pids（来自 train 标注）
    - 负样本 1 — 硬负样本：从 BM25 候选里挑非正样本的 pid（最难、最有信号）
    - 负样本 2 — in-batch negatives：同一 batch 其他 query 的正样本 passage 自动当负样本
    - 负样本 3 — 可选：从 corpus 随机采样的 easy negatives（比例可配）

损失：MultipleNegativesRankingLoss (sentence-transformers 内置)
相似度：cosine（向量 L2 归一化后用 IndexFlatIP 检索即可）

用法：
  # 从零开始（用官方 e5-small）：
  python train_biencoder.py --data-dir data --out-dir models/finetuned_e5_small

  # 用已训好的 checkpoint 继续训：
  python train_biencoder.py --resume models/finetuned_e5_small --epochs 2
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


# ============================================================
# 命令行
# ============================================================
def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", default="data")
    p.add_argument("--corpus", default=None, help="默认从 data-dir/corpus.txt 读")
    p.add_argument("--train-file", default=None, help="默认 data-dir/train.txt")
    p.add_argument("--base-model", default="intfloat/multilingual-e5-small")
    p.add_argument("--resume", default=None, help="从中断的 checkpoint 继续")
    p.add_argument("--out-dir", default="models/finetuned_e5_small")
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=3e-5)
    p.add_argument("--warmup-ratio", type=float, default=0.1)
    p.add_argument("--max-neg-per-query", type=int, default=4,
                   help="每个 query 搭配多少个硬负样本")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default=None)
    return p.parse_args()


# ============================================================
# 样本构造
# ============================================================
class TripletDataset(Dataset):
    """
    输出 (query_text, positive_text, [negative_texts...])
    每个样本是一个训练组：1 个 query + 1 个正样本 + N 个负样本
    """

    def __init__(
        self,
        corpus,                 # Dict[str, Passage]
        samples,                # List[QuerySample]
        max_neg_per_query: int = 4,
        seed: int = 42,
    ):
        self.corpus = corpus
        self.max_neg = max_neg_per_query
        self.rng = random.Random(seed)
        self.triplets: List[Tuple[str, str, List[str]]] = []
        self._build(samples)

    def _build(self, samples):
        for s in tqdm(samples, desc="构造 triplets"):
            if not s.positive_pids:
                continue  # 没有正样本的 query 跳过
            pos_pid = self.rng.choice(s.positive_pids)
            pos_text = self.corpus[pos_pid].text

            # 硬负样本：BM25 候选中排除正样本
            bm25_negs = [
                pid for pid in s.bm25_candidates
                if pid not in s.positive_pids and pid in self.corpus
            ]
            self.rng.shuffle(bm25_negs)
            hard_neg_pids = bm25_negs[:self.max_neg]

            # 若硬负不够，从 corpus 随机补（easy negative）
            if len(hard_neg_pids) < self.max_neg:
                all_pids = list(self.corpus.keys())
                exclude = set(s.positive_pids) | set(s.bm25_candidates)
                extra = [p for p in all_pids if p not in exclude]
                self.rng.shuffle(extra)
                hard_neg_pids += extra[: self.max_neg - len(hard_neg_pids)]

            neg_texts = [self.corpus[pid].text for pid in hard_neg_pids if pid in self.corpus]

            self.triplets.append((s.query, pos_text, neg_texts))

    def __len__(self):
        return len(self.triplets)

    def __getitem__(self, idx):
        q, pos, negs = self.triplets[idx]
        return (f"query: {q}", f"passage: {pos}", [f"passage: {n}" for n in negs])


# ============================================================
# collate —— sentence-transformers 的 MultipleNegativesRankingLoss
# 需要 (anchor, positive) 对，负样本用 in-batch + 显式 negatives
# 我们使用 DataLoader 的 collate 返回 (anchors, positives, negatives_list)
# ============================================================
def collate_fn(batch):
    # batch: [(q, pos, [neg1,neg2,...]), ...]
    anchors = [b[0] for b in batch]
    positives = [b[1] for b in batch]
    negatives = [b[2] for b in batch]
    return anchors, positives, negatives


# ============================================================
# 训练主循环
# ============================================================
def main():
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    os.makedirs(args.out_dir, exist_ok=True)

    # 1. 加载数据
    corpus_path = args.corpus or os.path.join(args.data_dir, "corpus.txt")
    train_path  = args.train_file or os.path.join(args.data_dir, "train.txt")
    print(f"[train_biencoder] 加载 corpus: {corpus_path}")
    corpus = load_corpus(corpus_path)
    print(f"[train_biencoder] corpus 大小: {len(corpus)}")
    samples = load_train_or_test(train_path, has_label=True)
    print(f"[train_biencoder] train queries: {len(samples)}")

    # 2. 构造数据集
    ds = TripletDataset(corpus, samples, args.max_neg_per_query, args.seed)
    print(f"[train_biencoder] triplets: {len(ds)}")

    # 3. 加载模型（用 Trainer API 训练，记录每步 loss 供报告画曲线）
    from datasets import Dataset as HFDataset
    from sentence_transformers import (
        SentenceTransformer,
        SentenceTransformerTrainer,
        SentenceTransformerTrainingArguments,
        losses,
    )

    base = args.resume or args.base_model
    print(f"[train_biencoder] base model: {base}")
    model = SentenceTransformer(base)

    # 4. (anchor, positive) 对；负样本靠 in-batch negatives
    train_dataset = HFDataset.from_dict({
        "anchor":    [q for q, pos, _n in ds.triplets],
        "positive":  [pos for q, pos, _n in ds.triplets],
    })

    # 5. 训练参数：logging_steps=1 保证小数据集也有足够 loss 采样点（>=5）
    targs = SentenceTransformerTrainingArguments(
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

    # 6. 训练
    trainer = SentenceTransformerTrainer(
        model=model,
        args=targs,
        train_dataset=train_dataset,
        loss=losses.MultipleNegativesRankingLoss(model=model),
    )
    trainer.train()
    model.save(args.out_dir)

    # 7. 导出 loss 曲线（train_args + loss_log）
    import json
    loss_log = [
        {"step": h["step"], "epoch": h.get("epoch"), "loss": h["loss"]}
        for h in trainer.state.log_history if "loss" in h
    ]
    with open(os.path.join(args.out_dir, "loss_log.json"), "w", encoding="utf-8") as f:
        json.dump(loss_log, f, ensure_ascii=False, indent=2)
    with open(os.path.join(args.out_dir, "train_args.json"), "w", encoding="utf-8") as f:
        json.dump(vars(args), f, ensure_ascii=False, indent=2)

    print(f"[train_biencoder] loss 采样点: {len(loss_log)}")
    print(f"[train_biencoder] ✅ 训练完成，权重在 {args.out_dir}")


if __name__ == "__main__":
    main()
