"""
exp_prompt_variants.py —— Q2 实验：3 版 prompt 对比

对 PROMPT_VARIANT ∈ {v1, v2, v3} 各跑一次完整推理（调用未修改的
inference_batch.py，仅通过环境变量切换 utils.py 里的模板），
然后在 test_open 上计算：

  - avg_sim        : pred_answer 与 gold 答案的句子相似度（utils.sentence_similarity）
  - hit_rate       : pred 包含 gold 关键片段的比例（gold=CANNOTANSWER 时要求严格相等）
  - compliance     : pred 是检索段落原文子串 或 CANNOTANSWER 的比例（防幻觉）
  - cannot_recall  : 无答案 query 正确输出 CANNOTANSWER 的比例

结果写 experiments/prompt_variants.json
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys

from utils import sentence_similarity

GOLD = {
    "q10": "巴黎",
    "q11": "生物体的遗传信息",
    "q12": "红色",
    "q13": "CANNOTANSWER",   # 超弦理论的验证实验 —— 语料库无答案
}


def run_variant(variant: str, llm_path: str, out_jsonl: str) -> list[dict]:
    env = dict(os.environ)
    env["PROMPT_VARIANT"] = variant
    cmd = [
        sys.executable, "inference_batch.py",
        "--data-dir", "data", "--models-dir", "models",
        "--biencoder", "models/finetuned_e5_small",
        "--crossencoder", "models/finetuned_msmarco_minilm",
        "--llm-model", llm_path,
        "--output", out_jsonl,
    ]
    print(f"[exp] 运行 variant={variant} ...")
    subprocess.run(cmd, env=env, check=True,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    with open(out_jsonl, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def evaluate(rows: list[dict], corpus_texts: dict[str, str]) -> dict:
    sims, hits, comps, cannot_ok, cannot_n = [], [], [], 0, 0
    details = []
    for r in rows:
        qid, pred = r["qid"], r["pred_answer"]
        gold = GOLD[qid]
        retrieved_texts = [corpus_texts[pid] for pid in r["retrieved_pids"] if pid in corpus_texts]

        if gold == "CANNOTANSWER":
            sim = 1.0 if pred == "CANNOTANSWER" else 0.0
            hit = sim == 1.0
            cannot_n += 1
            cannot_ok += int(hit)
        else:
            sim = sentence_similarity(pred, gold)
            hit = gold in pred or pred in gold

        comp = (pred == "CANNOTANSWER") or any(pred and pred in t for t in retrieved_texts)

        sims.append(sim)
        hits.append(float(hit))
        comps.append(float(comp))
        details.append({"qid": qid, "gold": gold, "pred": pred,
                        "sim": round(sim, 4), "hit": bool(hit), "compliant": bool(comp)})

    n = len(rows)
    return {
        "avg_sim": round(sum(sims) / n, 4),
        "hit_rate": round(sum(hits) / n, 4),
        "compliance": round(sum(comps) / n, 4),
        "cannot_recall": round(cannot_ok / cannot_n, 4) if cannot_n else None,
        "details": details,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--llm-model", required=True)
    ap.add_argument("--out", default="experiments/prompt_variants.json")
    args = ap.parse_args()

    from data_utils import load_corpus
    corpus = load_corpus("data/corpus.txt")
    corpus_texts = {pid: p.text for pid, p in corpus.items()}

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    results = {}
    for v in ["v1", "v2", "v3"]:
        rows = run_variant(v, args.llm_model, f"experiments/results_{v}.jsonl")
        results[v] = evaluate(rows, corpus_texts)
        m = results[v]
        print(f"[exp] {v}: avg_sim={m['avg_sim']} hit={m['hit_rate']} "
              f"compliance={m['compliance']} cannot={m['cannot_recall']}")

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"[exp] 已写入 {args.out}")


if __name__ == "__main__":
    main()
