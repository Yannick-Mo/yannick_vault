"""一键评测：检索指标 + 负例拒答率，与上次结果 diff。

只使用金标集的 holdout 段（留出集），避免与 calibrate.py 标定共用样本导致指标过拟合。
金标集样本量过小或仍是占位模板时直接以非零退出码中止，不写出 last_report.json。

用法：python scripts/eval.py [--top-k 10] [--answers]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from config import get_config
from core.logging_setup import setup_logging
from core.services import Services
from _eval_lib import (
    MAX_WINDOW,
    MIN_POSITIVE_SAMPLES,
    evaluate_retrieval,
    load_golden,
    split_golden,
    validate_golden,
)

METRIC_KEYS = ("recall@5", "recall@10", "mrr", "ndcg@10", "negative_refusal_rate")


def _normalize(text: str) -> str:
    return "".join(text.split())


def _answer_contained(expected: str, answer: str) -> bool:
    e, a = _normalize(expected), _normalize(answer)
    return bool(e and a and (e in a or a in e))


def _fmt(value: float | None) -> str:
    """指标为 None 表示该维度没有样本（不是 0 分），显示 N/A。"""
    return "N/A" if value is None else f"{value:.3f}"


def _answer_quality(svc, golden: dict) -> dict:
    """回答质量轻量指标：标准化子串包含率（负例/拒答不参与）。"""
    rows: list[dict] = []
    hits = 0
    for q in golden.get("positive", []):
        expected = (q.get("expected_answer") or "").strip()
        if not expected:
            continue
        result = svc.qa.answer(q["question"])
        row = {"question": q["question"], "refused": result.refused, "hit": False, "answer_head": ""}
        if not result.refused:
            hit = _answer_contained(expected, result.answer)
            hits += int(hit)
            row["hit"] = hit
            row["answer_head"] = result.answer[:60]
        rows.append(row)
    evaluated = sum(1 for r in rows if not r["refused"])
    return {
        "evaluated": evaluated,
        "answer_containment_rate": hits / evaluated if evaluated else None,
        "rows": rows,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--min-positive", type=int, default=MIN_POSITIVE_SAMPLES, help="正例样本量下限")
    parser.add_argument("--golden", type=Path, default=None, help="金标集路径（默认 evals/golden_set.json）")
    parser.add_argument("--answers", action="store_true", help="额外评测回答质量（调用 LLM，较慢）")
    parser.add_argument(
        "--allow-small",
        action="store_true",
        help="样本量过小/命中占位模板时仍打印参考指标（不会写出 last_report.json）",
    )
    args = parser.parse_args()

    # 指标窗口固定看前 10 条候选：top_k < 10 会让 recall@10 / ndcg@10 静默退化成更小的窗口。
    if args.top_k < MAX_WINDOW:
        print(
            f"⚠️ --top-k {args.top_k} < 指标窗口 {MAX_WINDOW}：recall@10 / ndcg@10 会静默退化成 "
            f"recall@{args.top_k}，已自动提升为 {MAX_WINDOW}。"
        )
        args.top_k = MAX_WINDOW

    golden = load_golden(args.golden)
    split = split_golden(golden)
    for w in split["warnings"]:
        print(f"⚠️ {w}")

    holdout = split["holdout"]
    print(
        f"评测集（holdout 段）：正例 {len(holdout.get('positive', []))}，"
        f"负例 {len(holdout.get('negative', []))}"
    )
    print(
        f"指标窗口：recall@5 → 前 {min(args.top_k, 5)} 条；"
        f"recall@10 / ndcg@10 → 前 {min(args.top_k, MAX_WINDOW)} 条（top_k={args.top_k}）"
    )

    # 金标集自检放在重活之前：占位模板 / 样本过小时直接中止，避免把假指标写成基线。
    problems = validate_golden(holdout, min_positive=args.min_positive)
    if problems:
        print("\n" + "=" * 64)
        print("❌ 金标集不可用于出指标，已中止（未写出 last_report.json）：")
        for p in problems:
            print(f"  - {p}")
        print("请把真实样本填进 evals/golden_set.json：calibrate 段供标定用，holdout 段供评测用。")
        print("=" * 64)
        if not args.allow_small:
            return 1
        print("（--allow-small：以下数字只是调试参考，不会写入 last_report.json。）")

    cfg = get_config()
    setup_logging(cfg.logs_dir)
    svc = Services(cfg)

    metrics = evaluate_retrieval(svc.retriever, holdout, top_k=args.top_k)

    print("\n========== 检索质量 ==========")
    for key in METRIC_KEYS:
        print(f"  {key}: {_fmt(metrics[key])}")
    if metrics["negative_refusal_rate"] is None:
        print("  （负例为 0：拒答率无法评估）")

    if args.answers:
        print("\n========== 回答质量（轻量） ==========")
        aq = _answer_quality(svc, holdout)
        print(f"  参与评测：{aq['evaluated']} 题（跳过无 expected_answer 或拒答）")
        print(f"  answer_containment_rate: {_fmt(aq['answer_containment_rate'])}")
        for r in aq["rows"]:
            if r["refused"]:
                print(f"  - [拒答] {r['question']}")
            else:
                mark = "命中" if r["hit"] else "未中"
                print(f"  - [{mark}] {r['question']}")
                print(f"      答案前 60 字: {r['answer_head']!r}")
        metrics["answer_containment_rate"] = aq["answer_containment_rate"]

    report_path = ROOT / "evals" / "last_report.json"
    can_write = not problems
    if report_path.exists() and can_write:
        prev = json.loads(report_path.read_text(encoding="utf-8"))
        print("\n========== 与上次对比 ==========")
        for key in METRIC_KEYS:
            cur, old = metrics[key], prev.get(key)
            if cur is None or old is None:
                print(f"  {key}: {_fmt(old)} -> {_fmt(cur)}  (缺失值，无法比较)")
                continue
            d = cur - old
            flag = "⚠️ 回退" if d < -0.01 else ("✅ 提升" if d > 0.005 else "—")
            print(f"  {key}: {old:.3f} -> {cur:.3f}  ({d:+.3f}) {flag}")

    if can_write:
        report = {k: metrics[k] for k in ("n_positive", "n_negative", "top_k", "windows") if k in metrics}
        report.update({k: metrics[k] for k in METRIC_KEYS})
        report["holdout_from_calibrate"] = split["holdout_from_calibrate"]
        if "answer_containment_rate" in metrics:
            report["answer_containment_rate"] = metrics["answer_containment_rate"]
        report["details"] = metrics["details"]
        report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    else:
        print("\n未写出 last_report.json（金标集自检未通过）。")

    print("\n未命中的正例：")
    for d in metrics["details"]:
        if not d["hit@10"]:
            print(f"  - {d['question']} (Top-1 分 {d['top1_score']})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
