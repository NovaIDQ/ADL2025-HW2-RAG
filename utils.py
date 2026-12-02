"""
utils.py —— 唯一可修改的文件（按作业要求）
职责：
  1) 构造 3 个 prompt：检索prompt、重排prompt（若LLM参与重排）、答案生成prompt
  2) 答案解析：从 LLM 返回文本里精准提取原文片段，或识别 CANNOTANSWER
  3) 其他小工具：句子相似度、简单 F1

⚠ 约束（作业要求）：
  - 答案必须取自检索到的正段落原文片段（禁止自由生成）
  - 无对应答案时严格输出 CANNOTANSWER
"""

from __future__ import annotations

import os
import re
from difflib import SequenceMatcher
from typing import List, Tuple


# ============================================================
# 3 个 Prompt 模板
# ============================================================

# 1) 检索后、重排前，可选让 LLM 先筛选一次候选（作业不强制，默认空实现）
RETRIEVAL_SCREEN_PROMPT = """你是一个严格的段落筛选器。给定用户问题和若干候选段落，
只输出最可能包含答案的段落编号列表（用逗号分隔），最多3条；
若没有任何候选可能回答问题，输出 NONE。

【用户问题】
{query}

【候选段落】
{candidates_text}

输出格式（严格遵守，不要加任何解释）：
- 有关键段落："0,2"（代表段落0和段落2）
- 无关："NONE"
"""


# 2) 核心：答案生成 Prompt —— 最关键的一个，直接影响评估
#    设计原则：
#      - 明确告知"只能从给定段落逐字抄"
#      - 明确告知"找不到答案必须输出 CANNOTANSWER"
#      - 给 few-shot 示例防止格式漂移
#
#    Q2 实验：3 个版本对比（通过环境变量 PROMPT_VARIANT 切换，默认 v3 最优版）
#      v1 baseline   ：一句话指令，无规则无示例
#      v2 rules      ：明确抽取规则 + CANNOTANSWER 约束，无示例
#      v3 rules+fewshot：规则 + 2 个 few-shot 示例（最终采用）

PROMPT_V1_BASELINE = """根据下面的参考段落回答用户问题。

【用户问题】
{query}

【参考段落】
{context}

答案："""

PROMPT_V2_RULES = """你是一个严谨的问答助手，必须严格遵守以下规则：

## 规则
1. 只能从【参考段落】中提取**原文片段**作为答案，禁止改写、总结、编造。
2. 如果参考段落中没有能直接回答问题的句子，**必须且只能**输出：CANNOTANSWER
3. 答案尽量简短，优先输出 5~30 个字的关键片段；如果答案是长句，保持原样。
4. 不要输出任何额外文字，包括解释、前缀、引号。

【用户问题】
{query}

【参考段落】
{context}

答案："""

PROMPT_V3_RULES_FEWSHOT = """你是一个严谨的问答助手，必须严格遵守以下规则：

## 规则
1. 只能从【参考段落】中提取**原文片段**作为答案，禁止改写、总结、编造。
2. 如果参考段落中没有能直接回答问题的句子，**必须且只能**输出：CANNOTANSWER
3. 答案尽量简短，优先输出 5~30 个字的关键片段；如果答案是长句，保持原样。
4. 不要输出任何额外文字，包括解释、前缀、引号。

## 示例
用户问题：法国首都是哪里？
参考段落：
[0] 法国是欧洲西部的国家，首都是巴黎。
答案：巴黎

用户问题：这本书的作者是谁？
参考段落：
[0] 这是一本关于机器学习的入门教材。
答案：CANNOTANSWER

---
现在回答：

【用户问题】
{query}

【参考段落】
{context}

答案："""

PROMPT_VARIANTS = {
    "v1": PROMPT_V1_BASELINE,
    "v2": PROMPT_V2_RULES,
    "v3": PROMPT_V3_RULES_FEWSHOT,
}

ANSWER_PROMPT = PROMPT_VARIANTS[os.environ.get("PROMPT_VARIANT", "v3")]


# 3) 重排 Prompt（若用 LLM 做 rerank，作业默认用 cross-encoder，此 prompt 作为备选）
RERANK_PROMPT = """你是一个段落相关性打分器。对每个段落，判断它是否直接包含回答用户问题所需的关键信息。

【用户问题】
{query}

【候选段落】
{candidates_text}

对每个段落输出一行：段落编号<TAB>分数(0~1)<TAB>1或0(是否相关)
只输出表格，不要加其他内容。
"""


# ============================================================
# Prompt 构造函数（给 inference_batch.py 调用）
# ============================================================

def build_answer_prompt(query: str, passages: List[Tuple[int, str]]) -> str:
    """
    passages: [(idx, text), ...]  重排后的 topN 段落，idx 是原始序号
    返回填好模板的 prompt
    """
    context_lines = []
    for idx, text in passages:
        # 截断，防止 LLM 超长
        clipped = text[:380] + ("..." if len(text) > 380 else "")
        context_lines.append(f"[{idx}] {clipped}")
    context = "\n".join(context_lines)
    # /no_think：关闭 Qwen3 的思考模式，直接输出最终答案
    # （否则 <think> 推理过程会耗尽生成预算，答案被截断）
    return ANSWER_PROMPT.format(query=query, context=context) + "\n/no_think"


def build_retrieval_screen_prompt(query: str, passages: List[Tuple[int, str]]) -> str:
    candidates_text = "\n".join(f"[{i}] {t[:300]}" for i, t in passages)
    return RETRIEVAL_SCREEN_PROMPT.format(query=query, candidates_text=candidates_text)


def build_rerank_prompt(query: str, passages: List[Tuple[int, str]]) -> str:
    candidates_text = "\n".join(f"[{i}] {t[:300]}" for i, t in passages)
    return RERANK_PROMPT.format(query=query, candidates_text=candidates_text)


# ============================================================
# 答案解析函数 —— 最关键，防止 LLM 输出污染评估
# ============================================================

_CANNOT_PATTERNS = [
    r"^\s*CANNOTANSWER\s*$",
    r"^\s*CANNOT\s+ANSWER\s*$",
    r"^\s*(我\s*)?无\s*法\s*回\s*答",
    r"^\s*(我\s*)?没\s*有.{0,4}答\s*案",
    r"^\s*(Sorry|sorry)\W{0,3}(can\s*not|cannot)\s+answer",
    r"^\s*(I\s+)?(can\s*not|cannot)\s+(answer|determine|find|provide)",
    r"^\s*(It\s+)?(is\s+)?(not\s+)?(possible|impossible)\s+to\s+(answer|determine)",
]


def _is_cannot_answer(text: str) -> bool:
    """宽松匹配 CANNOTANSWER，容错大小写/空格/中英文"""
    t = text.strip()
    if not t:
        return True
    for pat in _CANNOT_PATTERNS:
        if re.match(pat, t, flags=re.IGNORECASE):
            return True
    return False


def _clean_answer_text(text: str) -> str:
    """去掉引号、序号、解释性前缀，剥离 Qwen3 <think> 思考块"""
    t = text.strip()
    # 剥离 <think>...</think>（含未闭合的截断思考块）
    t = re.sub(r"<think>.*?</think>", "", t, flags=re.DOTALL)
    t = re.sub(r"<think>.*", "", t, flags=re.DOTALL)
    t = re.sub(r"</?think>", "", t)
    t = t.strip()
    # 去掉可能的"答案："前缀
    t = re.sub(r"^(?:答案|Answer|A)\s*[:：\-]\s*", "", t, flags=re.IGNORECASE)
    # 去掉首尾引号
    t = t.strip("\"'“”‘’")
    # 去掉 [编号] 前缀
    t = re.sub(r"^\[\d+\]\s*", "", t)
    # 只保留到第一行（防止 LLM 输出多行）
    t = t.split("\n")[0].strip()
    return t


def parse_llm_answer(llm_output: str, context_passages: List[str] | None = None) -> str:
    """
    从 LLM 原始输出中提取最终答案。

    逻辑：
      1) 先清洗掉各种前缀
      2) 检测 CANNOTANSWER
      3) 把剩下的文本和 context_passages 做模糊匹配，取最长的精确子串，
         确保最终答案**真的来自检索到的原文**（杜绝幻觉）
      4) 如果匹配不到（LLM 自由发挥了），降级返回清洗后的文本（并记录警告）

    Args:
        llm_output: LLM 原始生成文本
        context_passages: 提供给 LLM 的段落原文列表，用于验证答案出处

    Returns:
        最终答案字符串；若无解返回 "CANNOTANSWER"
    """
    cleaned = _clean_answer_text(llm_output)

    if _is_cannot_answer(cleaned):
        return "CANNOTANSWER"

    if not cleaned:
        return "CANNOTANSWER"

    # 没给 context 就直接返回清洗后的（调试用）
    if not context_passages:
        return cleaned

    # 从 context 段落里找最长的精确子串（确保答案真的来自原文）
    best_match = ""
    for passage in context_passages:
        # 在段落中查找与 cleaned 重叠度最高的片段
        match = _find_best_substring(cleaned, passage)
        if len(match) > len(best_match):
            best_match = match

    # 如果匹配到一个有意义的片段（>= 2 个字符，且覆盖 cleaned 的 60% 以上）
    if best_match and len(best_match) >= 2 and len(best_match) / max(len(cleaned), 1) >= 0.6:
        return best_match

    # 否则返回清洗后的，加标记让推理脚本注意
    # (实际评估时这个函数不做日志，这里保守返回 cleaned)
    return cleaned


def _find_best_substring(query_span: str, source: str) -> str:
    """在 source 中找与 query_span 最相似的连续子串"""
    if not query_span or not source:
        return ""
    sm = SequenceMatcher(None, query_span, source)
    match = sm.find_longest_match(0, len(query_span), 0, len(source))
    if match.size < 2:
        return ""
    # 返回 source 中对应的子串
    return source[match.b: match.b + match.size]


# ============================================================
# 评估辅助（句子相似度 / F1）
# ============================================================

def sentence_similarity(pred: str, gold: str) -> float:
    """基于字符级最长公共子序列的相似度，简单但有效"""
    if not pred or not gold:
        return 0.0
    return SequenceMatcher(None, pred, gold).ratio()


def exact_match(pred: str, gold: str) -> float:
    return 1.0 if pred.strip() == gold.strip() else 0.0


def simple_f1(pred: str, gold: str) -> float:
    """字符级 F1，中文问答常用"""
    p = set(pred.strip())
    g = set(gold.strip())
    if not p or not g:
        return 0.0
    hit = p & g
    precision = len(hit) / len(p)
    recall = len(hit) / len(g)
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


if __name__ == "__main__":
    # 快速自测
    outs = [
        "巴黎",
        "  答案：巴黎  ",
        "CANNOTANSWER",
        "无法回答",
        "答案：我无法回答这个问题",
        "法国的首都是巴黎这个城市",
    ]
    ctx = ["法国是欧洲西部的国家，首都是巴黎。"]
    for o in outs:
        print(f"  原始: {o!r:40s} -> 解析: {parse_llm_answer(o, ctx)!r}")
