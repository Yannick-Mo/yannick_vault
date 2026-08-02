"""拒答阈值自动标定：用金标集正/负例的 Top-1 分数分布，找最优 (绝对阈值, 分差)。

用法：python scripts/calibrate.py
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from config import get_config
from core.logging_setup import setup_logging
from core.services import Services
from _eval_lib import evaluate_refusal_curve, load_golden


def best_threshold(pos: list[float], neg: list[float], margin: float | None = None) -> tuple[float, float]:
    """在 abs_th × margin 网格上最大化 (正例不拒答率 + 负例拒答率)。

    判定与 qa_engine.should_refuse 一致：
        score < abs_th 且 (无第二候选 或 (score - second) < margin)
    标定只有 Top-1 分，保守假设第二候选与 Top-1 分差为 0（或无第二候选），
    分差条件退化为 margin > 0。
    平局时优先取靠近分数区间中点的 abs_th 与更大的 margin（更保守）。
    """
    def refused(top1: float, abs_th: float, margin: float) -> bool:
        return top1 < abs_th and 0.0 < margin

    if margin is None:
        margins = [round(0.05 * i, 2) for i in range(11)]  # 0.0 ~ 0.5 步长 0.05
    else:
        margins = [margin]

    lo = min(pos + neg + [0.0])
    hi = max(pos + neg + [1.0])
    abs_grid = [round(lo + 0.01 * i, 3) for i in range(int((hi - lo) / 0.01) + 1)]
    mid = (lo + hi) / 2.0

    best_score = -1.0
    best_abs, best_margin = abs_grid[0], margins[0]
    for abs_th in abs_grid:
        for m in margins:
            tp = sum(1 for s in pos if not refused(s, abs_th, m)) / max(len(pos), 1)
            tn = sum(1 for s in neg if refused(s, abs_th, m)) / max(len(neg), 1)
            score = tp + tn
            same_score = abs(score - best_score) <= 1e-9
            closer_mid = abs(abs_th - mid) < abs(best_abs - mid)
            same_abs = abs(abs_th - best_abs) < 1e-9
            if (
                score > best_score + 1e-9
                or (same_score and closer_mid)
                or (same_score and same_abs and m > best_margin)
            ):
                best_score = score
                best_abs, best_margin = abs_th, m
    return best_abs, best_margin


def main() -> None:
    cfg = get_config()
    setup_logging(cfg.logs_dir)
    svc = Services(cfg)

    golden = load_golden()
    dist = evaluate_refusal_curve(svc.retriever, golden)
    pos, neg = dist["positive_top1"], dist["negative_top1"]

    print(f"正例 Top-1 分：{len(pos)} 个，均值 {sum(pos)/len(pos):.3f}" if pos else "无正例")
    print(f"负例 Top-1 分：{len(neg)} 个，均值 {sum(neg)/len(neg):.3f}" if neg else "无负例")

    if not pos or not neg:
        print("金标集缺少正例或负例，无法标定。")
        return

    abs_th, margin = best_threshold(pos, neg)
    print(f"\n建议阈值：absolute_threshold={abs_th:.3f}  margin={margin:.2f}")
    print("可写入 settings.yaml 的 refusal 段。")

    # 可选：直接写入 settings.yaml
    if input("写入 settings.yaml？(y/N) ").strip().lower() == "y":
        import yaml

        cfg.refusal["absolute_threshold"] = abs_th
        cfg.refusal["margin"] = margin
        with open(cfg.root / "settings.yaml", "w", encoding="utf-8") as f:
            yaml.safe_dump(cfg.raw, f, allow_unicode=True, sort_keys=False)
        print("已写入。")


if __name__ == "__main__":
    main()
