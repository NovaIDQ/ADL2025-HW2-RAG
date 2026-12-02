#!/usr/bin/env bash
# ============================================================
# download.sh —— 仅下载任务资源，禁止任何pip/conda安装、训练、预处理
# 功能：
#   1) 创建 models/ 文件夹
#   2) 下载数据集（corpus.txt / qrels.txt / train.txt / test_open.txt）
#   3) 下载预处理索引（预先编码好的 FAISS 向量库 + sqlite 段落库）
#   4) 下载微调后的检索器/重排器权重（仅 download.sh 能交付的权重文件）
# 约束：
#   - 禁止下载原始完整模型 checkpoint（Qwen/e5/cross-encoder 权重由 transformers 首次运行时自行拉取）
#   - 下载总大小 ≤ 2GB
#   - csie机房 10MB/s 带宽下 1小时内跑完
# ============================================================
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MODELS_DIR="${ROOT_DIR}/models"
DATA_DIR="${ROOT_DIR}/data"
mkdir -p "${MODELS_DIR}" "${DATA_DIR}"

echo "[download.sh] 开始下载资源到 ${ROOT_DIR}"

# -------- 1. 数据集片段 --------
# 注：以下链接为占位符，需替换为你自己上传的网盘/直链，有效期保留到截止日后3周
CORPUS_URL="https://your-host.example.com/rag-resources/corpus.txt"
QRELS_URL="https://your-host.example.com/rag-resources/qrels.txt"
TRAIN_URL="https://your-host.example.com/rag-resources/train.txt"
TEST_URL="https://your-host.example.com/rag-resources/test_open.txt"

for pair in \
    "${CORPUS_URL}  corpus.txt" \
    "${QRELS_URL}   qrels.txt" \
    "${TRAIN_URL}    train.txt" \
    "${TEST_URL}     test_open.txt"; do
  url=$(echo $pair | awk '{print $1}')
  fname=$(echo $pair | awk '{print $2}')
  out="${DATA_DIR}/${fname}"
  if [ -f "${out}" ]; then
    echo "[skip] ${fname} 已存在"
  else
    echo "[下载] ${fname}"
    if command -v gdown &>/dev/null && echo "${url}" | grep -q "drive.google.com"; then
      gdown -O "${out}" "${url}"
    else
      wget -q --show-progress -O "${out}" "${url}" \
        || curl -L --progress-bar -o "${out}" "${url}"
    fi
  fi
done

# -------- 2. 预处理索引（FAISS + sqlite），供 save_embeddings.py 跳过重编码直接用 --------
FAISS_URL="https://your-host.example.com/rag-resources/corpus_e5.faiss.index"
SQLITE_URL="https://your-host.example.com/rag-resources/corpus.sqlite3"

for pair in \
    "${FAISS_URL}  corpus_e5.faiss.index" \
    "${SQLITE_URL} corpus.sqlite3"; do
  url=$(echo $pair | awk '{print $1}')
  fname=$(echo $pair | awk '{print $2}')
  out="${MODELS_DIR}/${fname}"
  if [ -f "${out}" ]; then
    echo "[skip] ${fname} 已存在"
  else
    echo "[下载] ${fname}"
    wget -q --show-progress -O "${out}" "${url}" \
      || curl -L --progress-bar -o "${out}" "${url}"
  fi
done

# -------- 3. 可选：微调后的检索器/重排器权重（若你在本地已训好，打包后上传） --------
BIENC_URL="https://your-host.example.com/rag-resources/finetuned_e5_small.tar.gz"
CROSSENC_URL="https://your-host.example.com/rag-resources/finetuned_msmarco_minilm.tar.gz"

for pair in \
    "${BIENC_URL}     finetuned_e5_small.tar.gz" \
    "${CROSSENC_URL}  finetuned_msmarco_minilm.tar.gz"; do
  url=$(echo $pair | awk '{print $1}')
  fname=$(echo $pair | awk '{print $2}')
  out="${MODELS_DIR}/${fname}"
  if [ -f "${out}" ]; then
    echo "[skip] ${fname} 已存在"
  else
    echo "[下载] ${fname}"
    wget -q --show-progress -O "${out}" "${url}" \
      || curl -L --progress-bar -o "${out}" "${url}"
    # 自动解压
    tar -xzf "${out}" -C "${MODELS_DIR}" && rm -f "${out}"
  fi
done

echo "[download.sh] 完成。models 目录内容："
ls -lh "${MODELS_DIR}"
echo "[download.sh] data 目录内容："
ls -lh "${DATA_DIR}"
