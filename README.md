# RAG 流水线：检索微调、提示词约束与动态段落数

这个仓库是 RAG 作业的全部代码、数据和结果，对应报告里的四个部分：检索器微调、重排器微调、提示词对比实验，以及用强化学习决定送入生成端的段落数。

数据很小。语料 20 段，训练查询 9 条（其中 8 条有正样本），测试 4 条，最后一条在语料里没有答案。指标怎么读，报告第 5 章有说明：Recall@10 在这个规模上恒为 1.0，真正能区分方案的是 MRR@10 和答案级指标。

## 环境

Python 3.12。依赖版本固定在 `requirements.txt`：

```bash
pip install -r requirements.txt
```

训练和推理默认用 GPU，没有 CUDA 时 `inference_batch.py` 会退到 CPU，速度会慢很多。

生成端用 Qwen3-1.7B，不参与训练。仓库不带模型权重，跑之前把命令里的 `<QWEN3_PATH>` 换成你本地的模型目录。

## 跑一遍

按顺序执行。第 2 步和第 4 步都是建索引，第一次用原始 e5，第二次换成微调后的 e5，这样索引和检索器是同一套权重。

```bash
# 1. 建目录、下数据（脚本里是占位链接，先改成真实直链；Windows 可用 download.ps1）
bash download.sh

# 2. 用原始 e5 建 FAISS + SQLite 索引
python save_embeddings.py --corpus data/corpus.txt --out-dir models \
    --biencoder-ckpt intfloat/multilingual-e5-small

# 3. 微调检索器（6 轮，批 4，学习率 3e-5）
python train_biencoder.py --data-dir data --out-dir models/finetuned_e5_small \
    --epochs 6 --batch-size 4 --lr 3e-5 --max-neg-per-query 4

# 4. 用微调后的检索器重建索引
python save_embeddings.py --corpus data/corpus.txt --out-dir models \
    --biencoder-ckpt models/finetuned_e5_small

# 5. 微调重排器（20 轮，批 8，学习率 5e-5，正负比 1:6）
python train_crossencoder.py --data-dir data --out-dir models/finetuned_msmarco_minilm \
    --epochs 20 --batch-size 8 --lr 5e-5 --neg-per-pos 6 --easy-neg-ratio 0.25

# 6. 端到端推理，结果写到 results.jsonl
python inference_batch.py --data-dir data --models-dir models \
    --biencoder models/finetuned_e5_small \
    --crossencoder models/finetuned_msmarco_minilm \
    --llm-model "<QWEN3_PATH>" \
    --retrieve-top-n 30 --bm25-top-n 20 --merge-top-n 40 --rerank-top-k 8 \
    --output results.jsonl

# 7. 提交前自检
python pre_submit_check.py
```

## 实验脚本

这些不是主流程，按需跑，结果都落在 `experiments/`。

```bash
# 检索侧离线评估：两种检索器 × 开/关重排
python evaluate_retrieval.py --models-dir models \
    --biencoder-ckpt models/finetuned_e5_small \
    --crossencoder-ckpt models/finetuned_msmarco_minilm \
    --out-json experiments/retrieval_metrics.json

# 送入段落数 K 的消融，ranking 可选 finetuned / base / bm25
python exp_topk_ablation.py --ranking finetuned --out experiments/topk_ablation.json

# 三版提示词对比
python exp_prompt_variants.py --llm-model "<QWEN3_PATH>"

# 强化学习策略：训练 + 与固定段落数基线对比
python train_rl_topm.py --timesteps 8000 \
    --crossencoder cross-encoder/ms-marco-MiniLM-L-12-v2 \
    --out-dir models/rl_topm_base --out-json experiments/rl_topm_base.json

# 用训练好的策略跑完整推理
python rl_inference.py --llm-model "<QWEN3_PATH>" \
    --rl-policy models/rl_topm/ppo_topm.zip --output results_rl.jsonl
```

## 主要结果

- 检索器微调：MRR@10 从 0.9167 到 0.9375
- 重排器微调：融合重排的 MRR@10 从 0.7656（原版）到 1.0000
- 提示词：答案平均相似度 0.2385 → 0.9605，原文合规率 0.25 → 1.0，拒答正确率 0 → 1.0
- 动态段落数：原版重排器环境下平均奖励 0.9212，固定 M=3 是 0.785，平均送入 2.62 段，命中率 1.0

每个数字的出处都在 `experiments/*.json` 和 `models/*/loss_log.json`，没有手填的。

## 目录

- `data/` 语料、训练/测试查询、BM25 候选
- `models/` 索引（faiss / sqlite / id_map）与两个微调后的模型
- `utils.py` 提示词模板和答案解析，作业允许改的就这一个文件
- `inference_batch.py` 推理骨架，测试阶段不动
- `train_biencoder.py` / `train_crossencoder.py` 两个训练脚本，训练时按步记录 loss
- `exp_*.py` 三组分析实验，`train_rl_topm.py` / `rl_inference.py` 是加分项
- `gen_figs.py` / `build_doc.py` 生成报告用的图和 docx

## 两点注意

`download.sh` 里的下载地址是占位的，提交前要换成有效期覆盖截止日后三周的直链。Bonus 用到的 `stable-baselines3` 和 `gymnasium` 已经写进 `requirements.txt`，按课程要求需要提前邮件申请。

报告见 `RAG实验报告.docx`。
