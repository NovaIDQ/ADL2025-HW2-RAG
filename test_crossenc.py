"""test_crossenc.py —— 最小验证 CrossEncoder 能否加载和推理"""
import sys, traceback

try:
    print("Loading CrossEncoder...")
    from sentence_transformers import CrossEncoder
    model = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-12-v2")
    print("OK: CrossEncoder loaded")

    pairs = [
        ["法国首都是什么", "法国首都是巴黎"],
        ["法国首都是什么", "德国首都是柏林"],
        ["DNA是什么", "DNA携带着遗传信息"],
    ]
    scores = model.predict(pairs)
    for (q, p), s in zip(pairs, scores):
        print(f"  score={s:.4f} | Q={q} | P={p}")
    print("✅ CrossEncoder 推理正常")
except Exception as e:
    print(f"❌ 报错: {e}")
    traceback.print_exc()
    sys.exit(1)
