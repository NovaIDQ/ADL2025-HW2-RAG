"""
train_rl_topm.py —— Bonus：强化学习 Dynamic Top-M 决策模块

目标：训练一个 RL 策略，对每个 query 动态决定"放多少段落进 prompt"（M ∈ [1,10]），
     在"命中正样本"与"prompt 长度成本"之间做权衡。

环境设计（gymnasium）：
  - 每个 episode = train.txt 里的一个 query
  - 状态 state（15 维，全部无需标签即可观测）：
      [0:10]  cross-encoder 对融合候选 top10 的相关性分数（降序）
      [10]    bi-encoder 向量检索 top1 余弦相似度
      [11]    cross-encoder top1 - top10 的分差（置信度间隔）
      [12]    融合候选总数 / 40（归一化）
      [13]    BM25 top1 候选在向量检索结果中的倒数排名（0 表示不在）
      [14]    上一步选择的 M / 10（本实现 episode 只有一步，恒为 0）
  - 动作 action：Discrete(10)，M = action + 1
  - 奖励 reward：
      hit = 1 若 top-M 重排结果中包含任一正样本段落，否则 0
      reward = hit - λ * (M / 10)     λ = 0.3（长度成本系数）
      → 鼓励用最小的 M 命中正样本

训练：stable-baselines3 PPO
对比基线：固定 M ∈ {3, 5, 8} 的平均 reward / hit-rate / 平均 M

用法：
  python train_rl_topm.py --timesteps 4000 --out-dir models/rl_topm
  python train_rl_topm.py --eval-only   # 只评估已训策略 vs 固定基线
"""

from __future__ import annotations

import argparse
import json
import os
from typing import List

import faiss
import numpy as np

from data_utils import load_corpus, load_train_or_test

MAX_M = 10
LAMBDA = 0.3


# ============================================================
# 预计算每个 query 的环境数据（检索 + 重排分数只算一次，训练时反复用）
# ============================================================
def build_env_cache(data_dir="data", models_dir="models",
                    biencoder="models/finetuned_e5_small",
                    crossencoder="models/finetuned_msmarco_minilm"):
    import torch
    from sentence_transformers import CrossEncoder, SentenceTransformer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    samples = load_train_or_test(os.path.join(data_dir, "train.txt"), has_label=True)
    corpus = load_corpus(os.path.join(data_dir, "corpus.txt"))
    with open(os.path.join(models_dir, "id_map.json"), "r", encoding="utf-8") as f:
        pids: List[str] = json.load(f)
    faiss_idx = faiss.read_index(os.path.join(models_dir, "corpus_e5.faiss.index"))

    bienc = SentenceTransformer(biencoder, device=device)
    crossenc = CrossEncoder(crossencoder)

    cache = []
    for s in samples:
        if not s.positive_pids:
            continue
        q_emb = bienc.encode([f"query: {s.query}"], normalize_embeddings=True,
                             convert_to_numpy=True, show_progress_bar=False).astype(np.float32)
        vec_scores, ids = faiss_idx.search(q_emb, 30)
        vec_pids = [pids[i] for i in ids[0] if i >= 0]
        vec_top1 = float(vec_scores[0][0]) if len(vec_scores[0]) else 0.0

        bm25_pids = s.bm25_candidates[:20]
        score = {}
        for i, pid in enumerate(vec_pids):
            score[pid] = score.get(pid, 0) + 1.0 / (i + 1)
        for i, pid in enumerate(bm25_pids):
            score[pid] = score.get(pid, 0) + 0.8 / (i + 1)
        merged = sorted(score.keys(), key=lambda p: score[p], reverse=True)[:40]

        pairs = [[s.query, corpus[pid].text] for pid in merged]
        ce_scores = crossenc.predict(pairs, show_progress_bar=False)
        ranked = sorted(zip(ce_scores, merged), key=lambda x: x[0], reverse=True)
        ranked_pids = [pid for _, pid in ranked]
        top10_scores = [float(x[0]) for x in ranked[:MAX_M]]
        top10_scores += [top10_scores[-1] if top10_scores else 0.0] * (MAX_M - len(top10_scores))

        # 命中位置（用于 reward）
        hit_rank = None
        for i, pid in enumerate(ranked_pids):
            if pid in s.positive_pids:
                hit_rank = i
                break

        # BM25 top1 在向量结果中的倒数排名
        bm25_top1 = bm25_pids[0] if bm25_pids else None
        inv_rank = 0.0
        if bm25_top1 in vec_pids:
            inv_rank = 1.0 / (vec_pids.index(bm25_top1) + 1)

        state = np.array(
            top10_scores
            + [vec_top1,
               top10_scores[0] - top10_scores[-1] if top10_scores else 0.0,
               len(merged) / 40.0,
               inv_rank,
               0.0],
            dtype=np.float32,
        )
        cache.append({"qid": s.qid, "state": state, "hit_rank": hit_rank,
                      "ranked_pids": ranked_pids})
    return cache


# ============================================================
# gymnasium 环境
# ============================================================
def make_env(cache):
    import gymnasium as gym
    from gymnasium import spaces

    class TopMEnv(gym.Env):
        metadata = {"render_modes": []}

        def __init__(self):
            super().__init__()
            self.observation_space = spaces.Box(low=-np.inf, high=np.inf,
                                                shape=(15,), dtype=np.float32)
            self.action_space = spaces.Discrete(MAX_M)
            self._idx = 0
            self._order = np.random.permutation(len(cache))

        def reset(self, *, seed=None, options=None):
            super().reset(seed=seed)
            if self._idx >= len(self._order):
                self._order = np.random.permutation(len(cache))
                self._idx = 0
            self._cur = cache[self._order[self._idx]]
            self._idx += 1
            return self._cur["state"], {}

        def step(self, action):
            m = int(action) + 1
            hit_rank = self._cur["hit_rank"]
            hit = 1.0 if (hit_rank is not None and hit_rank < m) else 0.0
            reward = hit - LAMBDA * (m / MAX_M)
            info = {"m": m, "hit": hit, "qid": self._cur["qid"]}
            return self._cur["state"], reward, True, False, info

    return TopMEnv()


# ============================================================
# 评估：RL 策略 vs 固定 M 基线
# ============================================================
def evaluate(cache, policy=None) -> dict:
    def run(select_m):
        rewards, hits, ms = [], [], []
        for item in cache:
            m = select_m(item)
            hit = 1.0 if (item["hit_rank"] is not None and item["hit_rank"] < m) else 0.0
            rewards.append(hit - LAMBDA * (m / MAX_M))
            hits.append(hit)
            ms.append(m)
        return {"avg_reward": round(float(np.mean(rewards)), 4),
                "hit_rate": round(float(np.mean(hits)), 4),
                "avg_m": round(float(np.mean(ms)), 2)}

    results = {f"fixed_m{m}": run(lambda item, m=m: m) for m in (3, 5, 8)}
    if policy is not None:
        results["rl_policy"] = run(
            lambda item: int(policy.predict(item["state"], deterministic=True)[0]) + 1
        )
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--timesteps", type=int, default=4000)
    ap.add_argument("--crossencoder", default="models/finetuned_msmarco_minilm")
    ap.add_argument("--out-dir", default="models/rl_topm")
    ap.add_argument("--eval-only", action="store_true")
    ap.add_argument("--out-json", default="experiments/rl_topm.json")
    args = ap.parse_args()

    print("[rl] 构建环境缓存（检索+重排分数预计算）...")
    cache = build_env_cache(crossencoder=args.crossencoder)
    print(f"[rl] 训练 query 数: {len(cache)}")

    os.makedirs(args.out_dir, exist_ok=True)
    os.makedirs(os.path.dirname(args.out_json), exist_ok=True)
    model_path = os.path.join(args.out_dir, "ppo_topm.zip")

    policy = None
    if not args.eval_only:
        from stable_baselines3 import PPO
        env = make_env(cache)
        model = PPO("MlpPolicy", env, verbose=0, seed=42,
                    n_steps=64, batch_size=32, n_epochs=10,
                    learning_rate=3e-4, gamma=0.0)  # 单步 episode，gamma=0
        model.learn(total_timesteps=args.timesteps)
        model.save(model_path)
        print(f"[rl] 策略已保存: {model_path}")
        policy = model
    elif os.path.exists(model_path):
        from stable_baselines3 import PPO
        policy = PPO.load(model_path)

    results = evaluate(cache, policy)
    print(json.dumps(results, ensure_ascii=False, indent=2))
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"[rl] 结果已写入 {args.out_json}")


if __name__ == "__main__":
    main()
