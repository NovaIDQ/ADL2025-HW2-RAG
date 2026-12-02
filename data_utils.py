"""
data_utils.py —— 数据读取与校验工具
负责加载 corpus / qrels / train / test_open 四个文件，统一成标准结构。

文件格式约定（需与作业提供方对齐）：
  corpus.txt   : 每行 "pid<TAB>段落原文"
  qrels.txt    : 每行 "query_id<TAB>pid<TAB>相关性标签(0/1)"
  train.txt    : 每行 "query_id<TAB>query文本<TAB>正样本pid列表(逗号分隔)<TAB>BM25候选pid列表(逗号分隔)"
  test_open.txt: 同 train.txt，但无正样本标签（测试时隐藏）
"""

from __future__ import annotations

import os
import sqlite3
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple


# ============================================================
# 数据类定义
# ============================================================
@dataclass
class Passage:
    pid: str
    text: str


@dataclass
class QuerySample:
    qid: str
    query: str
    positive_pids: List[str] = field(default_factory=list)
    bm25_candidates: List[str] = field(default_factory=list)


# ============================================================
# 基础 txt 读取
# ============================================================
def load_corpus(path: str) -> Dict[str, Passage]:
    """读取 corpus.txt -> {pid: Passage}"""
    corpus: Dict[str, Passage] = {}
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split("\t", 1)
            if len(parts) < 2:
                continue
            pid, text = parts[0], parts[1]
            corpus[pid] = Passage(pid=pid, text=text)
    return corpus


def load_qrels(path: str) -> Dict[str, List[str]]:
    """读取 qrels.txt -> {qid: [正样本pid, ...]}"""
    qrels: Dict[str, List[str]] = {}
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split("\t")
            qid, pid = parts[0], parts[1]
            label = int(parts[2]) if len(parts) >= 3 else 1
            if label > 0:
                qrels.setdefault(qid, []).append(pid)
    return qrels


def _parse_pid_list(s: str) -> List[str]:
    s = s.strip()
    if not s or s.lower() in {"none", "-", "null"}:
        return []
    return [p.strip() for p in s.split(",") if p.strip()]


def load_train_or_test(path: str, has_label: bool = True) -> List[QuerySample]:
    """读取 train.txt / test_open.txt"""
    samples: List[QuerySample] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split("\t")
            qid = parts[0]
            query = parts[1] if len(parts) >= 2 else ""
            positives = _parse_pid_list(parts[2]) if has_label and len(parts) >= 3 else []
            bm25 = _parse_pid_list(parts[3]) if len(parts) >= 4 else []
            samples.append(QuerySample(
                qid=qid,
                query=query,
                positive_pids=positives,
                bm25_candidates=bm25,
            ))
    return samples


# ============================================================
# sqlite 段落库（save_embeddings.py 写入；推理时只读）
# ============================================================
SQLITE_SCHEMA = """
CREATE TABLE IF NOT EXISTS passages (
    pid TEXT PRIMARY KEY,
    text TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_passages_pid ON passages(pid);
"""


def build_sqlite(corpus: Dict[str, Passage], sqlite_path: str) -> None:
    """把 corpus 写入 sqlite，供推理阶段按 pid 快速取原文"""
    os.makedirs(os.path.dirname(sqlite_path) or ".", exist_ok=True)
    if os.path.exists(sqlite_path):
        os.remove(sqlite_path)
    conn = sqlite3.connect(sqlite_path)
    conn.executescript(SQLITE_SCHEMA)
    rows = [(p.pid, p.text) for p in corpus.values()]
    conn.executemany("INSERT INTO passages(pid, text) VALUES(?, ?)", rows)
    conn.commit()
    conn.close()


class PassageDB:
    """推理阶段用：按 pid 批量取段落原文"""

    def __init__(self, sqlite_path: str):
        self.conn = sqlite3.connect(sqlite_path, check_same_thread=False)
        self.conn.row_factory = sqlite3.Row

    def get_text(self, pid: str) -> Optional[str]:
        row = self.conn.execute("SELECT text FROM passages WHERE pid=?", (pid,)).fetchone()
        return row["text"] if row else None

    def get_batch(self, pids: List[str]) -> Dict[str, str]:
        if not pids:
            return {}
        placeholders = ",".join("?" * len(pids))
        rows = self.conn.execute(
            f"SELECT pid, text FROM passages WHERE pid IN ({placeholders})", pids
        ).fetchall()
        return {r["pid"]: r["text"] for r in rows}

    def __len__(self) -> int:
        return self.conn.execute("SELECT COUNT(*) FROM passages").fetchone()[0]

    def close(self):
        self.conn.close()


# ============================================================
# 校验：对齐关系
# ============================================================
def validate_alignment(
    corpus: Dict[str, Passage],
    qrels: Dict[str, List[str]],
    train: List[QuerySample],
    test: Optional[List[QuerySample]] = None,
) -> None:
    """打印对齐情况，发现明显的数据错误"""
    errors = []
    for qid, pids in qrels.items():
        for pid in pids:
            if pid not in corpus:
                errors.append(f"[qrels] {qid} -> pid={pid} 不在 corpus 中")
    for sample in train:
        for pid in sample.positive_pids:
            if pid not in corpus:
                errors.append(f"[train] {sample.qid} 正样本 pid={pid} 不在 corpus 中")
        for pid in sample.bm25_candidates:
            if pid not in corpus:
                errors.append(f"[train] {sample.qid} BM25候选 pid={pid} 不在 corpus 中")
    if test is not None:
        for sample in test:
            for pid in sample.bm25_candidates:
                if pid not in corpus:
                    errors.append(f"[test] {sample.qid} BM25候选 pid={pid} 不在 corpus 中")

    print(f"corpus 段落数:  {len(corpus)}")
    print(f"qrels 标注数:  {len(qrels)}")
    print(f"train queries: {len(train)}")
    if test is not None:
        print(f"test  queries: {len(test)}")
    if errors:
        print(f"\n⚠ 发现 {len(errors)} 处对齐错误（前20条）：")
        for e in errors[:20]:
            print(" ", e)
    else:
        print("✓ 数据对齐校验通过")


# ============================================================
# 评估指标
# ============================================================
def recall_at_k(retrieved: List[str], relevant: List[str], k: int = 10) -> float:
    top = retrieved[:k]
    rel_set = set(relevant)
    hits = sum(1 for p in top if p in rel_set)
    return hits / len(rel_set) if rel_set else 0.0


def mrr_at_k(retrieved: List[str], relevant: List[str], k: int = 10) -> float:
    top = retrieved[:k]
    rel_set = set(relevant)
    for i, pid in enumerate(top, 1):
        if pid in rel_set:
            return 1.0 / i
    return 0.0


if __name__ == "__main__":
    import sys
    if len(sys.argv) < 2:
        print("用法: python data_utils.py <data_dir>")
        sys.exit(1)
    d = sys.argv[1]
    corpus = load_corpus(os.path.join(d, "corpus.txt"))
    qrels = load_qrels(os.path.join(d, "qrels.txt"))
    train = load_train_or_test(os.path.join(d, "train.txt"), has_label=True)
    test_path = os.path.join(d, "test_open.txt")
    test = load_train_or_test(test_path, has_label=False) if os.path.exists(test_path) else None
    validate_alignment(corpus, qrels, train, test)
