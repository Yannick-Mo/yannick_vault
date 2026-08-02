"""一键评测：检索指标 + 负例拒答率，与上次结果 diff。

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
from _eval_lib import evaluate_retrieval, load_golden


def _normalize(text: str) -> str:
    return "".join(text.split())


def _answer_contained(expected: str, answer: str) -> bool:
    e, a = _normalize(expected), _normalize(answer)
    return bool(e and a and (e in a or a in e))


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
        "answer_containment_rate": hits / evaluated if evaluated else 0.0,
        "rows": rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--answers", action="store_true", help="额外评测回答质量（调用 LLM，较慢）")
    args = parser.parse_args()

    cfg = get_config()
    setup_logging(cfg.logs_dir)
    svc = Services(cfg)

    golden = load_golden()
    print(f"金标集：正例 {len(golden.get('positive', []))}，负例 {len(golden.get('negative', []))}")
    metrics = evaluate_retrieval(svc.retriever, golden, top_k=args.top_k)

    print("\n========== 检索质量 ==========")
    for key in ("recall@5", "recall@10", "mrr", "ndcg@10", "negative_refusal_rate"):
        print(f"  {key}: {metrics[key]:.3f}")

    if args.answers:
        print("\n========== 回答质量（轻量） ==========")
        aq = _answer_quality(svc, golden)
        print(f"  参与评测：{aq['evaluated']} 题（跳过无 expected_answer 或拒答）")
        print(f"  answer_containment_rate: {aq['answer_containment_rate']:.3f}")
        for r in aq["rows"]:
            if r["refused"]:
                print(f"  - [拒答] {r['question']}")
            else:
                mark = "命中" if r["hit"] else "未中"
                print(f"  - [{mark}] {r['question']}")
                print(f"      答案前 60 字: {r['answer_head']!r}")
        metrics["answer_containment_rate"] = aq["answer_containment_rate"]

    report_path = ROOT / "evals" / "last_report.json"
    if report_path.exists():
        prev = json.loads(report_path.read_text(encoding="utf-8"))
        print("\n========== 与上次对比 ==========")
        for key in ("recall@5", "recall@10", "mrr", "ndcg@10", "negative_refusal_rate"):
            d = metrics[key] - prev.get(key, 0.0)
            flag = "⚠️ 回退" if d < -0.01 else ("✅ 提升" if d > 0.005 else "—")
            print(f"  {key}: {prev.get(key, 0.0):.3f} -> {metrics[key]:.3f}  ({d:+.3f}) {flag}")
    report_path.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n未命中的正例：")
    for d in metrics["details"]:
        if not d["hit@10"]:
            print(f"  - {d['question']} (Top-1 分 {d['top1_score']})")


if __name__ == "__main__":
    main()
