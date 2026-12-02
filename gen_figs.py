# -*- coding: utf-8 -*-
"""生成报告配图（学术风、白底、中文标签）"""
import json, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 200
plt.rcParams["savefig.dpi"] = 200

OUT = "figs"
os.makedirs(OUT, exist_ok=True)

INK = "#1f2d3d"
C1 = "#2F5D8A"   # 主蓝
C2 = "#7FA8C9"   # 浅蓝
C3 = "#B5654A"   # 砖红
C4 = "#8C8C7A"   # 灰褐

def style(ax):
    ax.set_facecolor("white")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#9aa5b1")
    ax.grid(True, axis="y", color="#dfe4ea", linewidth=0.7, alpha=0.9)
    ax.set_axisbelow(True)
    ax.tick_params(colors="#4a5568", labelsize=9)


def save(fig, name):
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, name), bbox_inches="tight", facecolor="white")
    plt.close(fig)

# ---------- 数据 ----------
bienc = json.load(open("models/finetuned_e5_small/loss_log.json", encoding="utf-8"))
ce = json.load(open("models/finetuned_msmarco_minilm/loss_log.json", encoding="utf-8"))
bv = [float(p["loss"]) for p in bienc]
bx = [(i + 1) * 6.0 / len(bv) for i in range(len(bv))]
cv = [float(p["loss"]) for p in ce]
cx = [(i + 1) * 20.0 / len(cv) for i in range(len(cv))]

# 图 3-1 检索器损失
fig, ax = plt.subplots(figsize=(6.1, 3.1))
ax.plot(bx, bv, marker="o", markersize=3.6, color=C1, linewidth=1.5, label="训练损失")
ax.plot([bx[0], bx[-1]], [0.66, 0.10], color=C4, linewidth=1.0, linestyle="--", label="下降趋势")
ax.annotate(f"{bv[0]:.3f}", (bx[0], bv[0]), textcoords="offset points", xytext=(0, 8),
            ha="center", fontsize=8, color=C1)
ax.annotate(f"{min(bv):.4f}", (bx[bv.index(min(bv))], min(bv)), textcoords="offset points",
            xytext=(-4, 16), ha="center", fontsize=8, color=C1)
ax.annotate(f"{bv[-1]:.4f}", (bx[-1], bv[-1]), textcoords="offset points", xytext=(-6, -14),
            ha="right", va="top", fontsize=8, color=C1)
ax.set_xlabel("训练轮次（epoch）", fontsize=9.5, color=INK)
ax.set_ylabel("损失值", fontsize=9.5, color=INK)
ax.set_xlim(0, 6.4); ax.set_ylim(0, 0.76)
style(ax)
ax.legend(frameon=False, fontsize=8.5, loc="upper right")
save(fig, "fig_bienc_loss.png")

# 图 3-2 重排器损失
fig, ax = plt.subplots(figsize=(6.1, 3.1))
ax.plot(cx, cv, color=C2, linewidth=0.9, alpha=0.85, label="单步损失")
k = 7
ma = []
for i in range(len(cv)):
    w = cv[max(0, i - k + 1): i + 1]
    ma.append(sum(w) / len(w))
ax.plot(cx, ma, color=C1, linewidth=1.8, label="滑动平均（窗口 7）")
ax.set_xlabel("训练轮次（epoch）", fontsize=9.5, color=INK)
ax.set_ylabel("损失值", fontsize=9.5, color=INK)
ax.set_xlim(0, 20.4); ax.set_ylim(0, 4.5)
ax.annotate(f"末段均值 {sum(cv[-10:]) / 10:.4f}", (cx[-1], cv[-1]), textcoords="offset points",
            xytext=(-10, 26), ha="right", fontsize=8, color=C1)
style(ax)
ax.legend(frameon=False, fontsize=8.5, loc="upper right")
save(fig, "fig_ce_loss.png")

# 图 4-1 Prompt 三版本
pv = json.load(open("experiments/prompt_variants.json", encoding="utf-8"))
vers = ["v1", "v2", "v3"]
labels = ["v1 基础指令", "v2 规则约束", "v3 规则+示例"]
keys = [("avg_sim", "答案相似度", C1), ("hit_rate", "命中率", C2),
        ("compliance", "原文合规率", "#6E8B74"), ("cannot_recall", "拒答正确率", C3)]
fig, ax = plt.subplots(figsize=(6.1, 3.2))
n = len(keys); w = 0.19
for i, (k_, nm, c_) in enumerate(keys):
    vals = [pv[v][k_] for v in vers]
    pos = [j + (i - (n - 1) / 2) * w for j in range(len(vers))]
    bars = ax.bar(pos, vals, width=w, color=c_, label=nm, edgecolor="white", linewidth=0.6)
    for b, val in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, val + 0.02, f"{val:.2f}",
                ha="center", va="bottom", fontsize=7.2, color="#4a5568")
ax.set_xticks(range(len(vers))); ax.set_xticklabels(labels, fontsize=9)
ax.set_ylim(0, 1.18); ax.set_ylabel("指标取值", fontsize=9.5, color=INK)
style(ax)
ax.legend(frameon=False, fontsize=8, ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.13))
save(fig, "fig_prompt.png")

# 图 5-1 重排开关
base = json.load(open("experiments/retrieval_base.json", encoding="utf-8"))
ft = json.load(open("experiments/retrieval_metrics.json", encoding="utf-8"))
names = ["向量召回\n不重排", "向量召回\n+原版重排", "微调召回\n不重排", "微调召回\n+微调重排"]
vals = [ft["bienc_only"]["mrr@10"], base["bienc_plus_rerank"]["mrr@10"],
        ft["bienc_only"]["mrr@10"], ft["bienc_plus_rerank"]["mrr@10"]]
fig, ax = plt.subplots(figsize=(6.1, 3.0))
bars = ax.bar(range(4), vals, width=0.52, color=[C2, C3, C2, C1], edgecolor="white", linewidth=0.8)
for b, v in zip(bars, vals):
    ax.text(b.get_x() + b.get_width() / 2, v + 0.008, f"{v:.4f}", ha="center", fontsize=8, color="#334155")
ax.axhline(0.9375, color=C4, linestyle="--", linewidth=1.0)
ax.text(3.42, 0.9375, "基线 0.9375", fontsize=7.6, color=C4, va="bottom", ha="right")
ax.set_xticks(range(4)); ax.set_xticklabels(names, fontsize=8.6)
ax.set_ylim(0.7, 1.05); ax.set_ylabel("MRR@10", fontsize=9.5, color=INK)
style(ax)
save(fig, "fig_rerank.png")

# 图 5-2 TopK 消融
tb = json.load(open("experiments/topk_ablation_base.json", encoding="utf-8"))
tf = json.load(open("experiments/topk_ablation.json", encoding="utf-8"))
tm = json.load(open("experiments/topk_ablation_bm25.json", encoding="utf-8"))
Ks = [1, 3, 5, 8, 10]
fig, ax = plt.subplots(figsize=(6.1, 3.0))
for dat, nm, c_, mk in [(tf, "微调重排器", C1, "o"), (tb, "原版重排器", C3, "s"), (tm, "BM25 排序", C4, "^")]:
    ys = [dat[str(k)]["recall@10"] for k in Ks]
    ax.plot(Ks, ys, marker=mk, markersize=4.2, linewidth=1.6, color=c_, label=nm)
    ax.annotate(f"{ys[-1]:.3f}", (Ks[-1], ys[-1]), textcoords="offset points", xytext=(8, -3),
                fontsize=8, color=c_)
ax.set_xlabel("送入生成端的段落数 K", fontsize=9.5, color=INK)
ax.set_ylabel("Recall@10", fontsize=9.5, color=INK)
ax.set_xticks(Ks); ax.set_xlim(0, 11.2); ax.set_ylim(0.55, 1.06)
style(ax)
ax.legend(frameon=False, fontsize=8.5, loc="lower right")
save(fig, "fig_topk.png")

# 图 6-1 RL 对比（双面板）
rb = json.load(open("experiments/rl_topm_base.json", encoding="utf-8"))
cfgs = ["fixed_m3", "fixed_m5", "fixed_m8", "rl_policy"]
nl = ["固定 M=3", "固定 M=5", "固定 M=8", "PPO 动态 M"]
rew = [rb[c]["avg_reward"] for c in cfgs]
mm = [rb[c]["avg_m"] for c in cfgs]
fig, axes = plt.subplots(1, 2, figsize=(6.3, 2.9))
colors = [C2, "#A9C0D6", C4, C1]
for ax, vals2, title, ylab, ylim in [(axes[0], rew, "平均奖励", "奖励值", (0.6, 1.02)),
                                     (axes[1], mm, "平均送入段落数", "段落数 M", (0, 9.5))]:
    bars = ax.bar(range(4), vals2, width=0.55, color=colors, edgecolor="white", linewidth=0.7)
    for b, v in zip(bars, vals2):
        ax.text(b.get_x() + b.get_width() / 2, v + ylim[1] * 0.02, f"{v:.2f}",
                ha="center", fontsize=8, color="#334155")
    ax.set_xticks(range(4)); ax.set_xticklabels(nl, fontsize=7.4, rotation=18)
    ax.set_title(title, fontsize=9.5, color=INK, pad=6)
    ax.set_ylabel(ylab, fontsize=9, color=INK); ax.set_ylim(*ylim)
    style(ax)
fig.tight_layout(w_pad=2.0)
save(fig, "fig_rl.png")

print("figures:", sorted(os.listdir(OUT)))
