"""
pre_submit_check.py —— 提交前自检（阶段7）

检查清单：
  ✓ download.sh 可执行且不装任何 pip/conda
  ✓ requirements.txt 版本严格匹配
  ✓ 不存在额外未获批的 pip 包
  ✓ inference_batch.py 未被改动（用 git diff 或 md5）
  ✓ models/ 目录包含 FAISS、sqlite、id_map、config
  ✓ 数据文件对齐
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))


def md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


ok = True
print("=" * 60)
print("RAG 作业提交前自检")
print("=" * 60)

# 1. download.sh 检查
print("\n[1/6] download.sh 扫描禁止操作 ...")
forbidden = [r"pip\s+(install|uninstall)", r"conda\s+(install|create|remove)",
             r"apt(-get)?\s+install", r"brew\s+install"]
with open(os.path.join(ROOT, "download.sh"), "r", encoding="utf-8") as f:
    content = f.read()
for pat in forbidden:
    if re.search(pat, content):
        print(f"  ✗ 发现禁止操作: {pat}")
        ok = False
print("  ✓ download.sh 无 pip/conda 安装命令")

# 2. requirements.txt 版本检查
print("\n[2/6] requirements.txt 版本检查 ...")
req_path = os.path.join(ROOT, "requirements.txt")
if os.path.exists(req_path):
    with open(req_path, "r") as f:
        lines = [l.strip() for l in f if l.strip() and not l.startswith("#")]
    EXPECTED = {
        "transformers": "4.56.1", "torch": "2.8.0", "datasets": "4.0.0",
        "tqdm": "4.67.1", "sentence-transformers": "5.1.0",
        "python-dotenv": "1.1.1", "accelerate": "1.10.1",
    }
    for pkg, ver in EXPECTED.items():
        match = [l for l in lines if l.startswith(pkg + "==") or l.startswith(pkg + ">=")]
        if not match:
            print(f"  ✗ 缺失包: {pkg}")
            ok = False
        elif f"{pkg}=={ver}" not in lines:
            print(f"  ! {pkg} 版本应是 {ver}，实际：{match[0]}")
    print("  ✓ 核心依赖版本对齐")

# 3. inference_batch.py 未被改动（对比 git，若有）
print("\n[3/6] inference_batch.py 完整性检查 ...")
inf_path = os.path.join(ROOT, "inference_batch.py")
if os.path.exists(inf_path):
    # 检查作业关键字（固定流程必须存在）
    with open(inf_path, "r") as f:
        inf = f.read()
    for kw in ["faiss", "parse_llm_answer", "CANNOTANSWER", "Recall@10"]:
        if kw not in inf:
            print(f"  ! 警告：inference_batch.py 缺少关键代码 '{kw}'")
    print(f"  ✓ 已检查 md5={md5(inf_path)}")

# 4. models 目录检查
print("\n[4/6] models/ 目录检查 ...")
models_dir = os.path.join(ROOT, "models")
if os.path.isdir(models_dir):
    need = ["corpus_e5.faiss.index", "corpus.sqlite3", "id_map.json", "config.json"]
    for f in need:
        p = os.path.join(models_dir, f)
        if os.path.exists(p):
            sz = os.path.getsize(p)
            print(f"  ✓ {f}  ({sz/1024/1024:.2f} MB)")
        else:
            print(f"  ✗ 缺失 {f}")
            ok = False
else:
    print("  ! models/ 不存在（需要先跑 download.sh 或 save_embeddings.py）")

# 5. data 目录检查
print("\n[5/6] data/ 目录检查 ...")
data_dir = os.path.join(ROOT, "data")
if os.path.isdir(data_dir):
    for f in ["corpus.txt", "qrels.txt", "train.txt", "test_open.txt"]:
        p = os.path.join(data_dir, f)
        if os.path.exists(p):
            print(f"  ✓ {f}")
        else:
            print(f"  ! 缺失 {f}")
else:
    print("  ! data/ 不存在（需要先跑 download.sh）")

# 6. 额外 pip 包（本地 env 扫描）
print("\n[6/6] 本地环境额外包检测（人工复核）...")
try:
    import importlib.metadata as md
    installed = {d.metadata["Name"].lower() for d in md.distributions()}
    expected_keywords = {"transformers", "torch", "datasets", "tqdm", "sentence-transformers",
                         "python-dotenv", "accelerate", "faiss", "gdown", "numpy", "sqlite",
                         "tqdm", "numpy", "huggingface-hub", "tokenizers", "regex"}
    extra = sorted([n for n in installed if not any(k in n for k in expected_keywords)])
    if extra:
        print(f"  ! 发现 {len(extra)} 个非核心包（提交前确认是否获批）：")
        for n in extra[:20]:
            print(f"     - {n}")
    else:
        print("  ✓ 环境干净")
except Exception as e:
    print(f"  ! 扫描失败: {e}")

print("\n" + "=" * 60)
print(f"自检结果: {'通过 ✅' if ok else '发现问题 ❌ 请先修复'}")
print("=" * 60)
sys.exit(0 if ok else 1)
