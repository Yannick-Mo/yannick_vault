"""拒答阈值自动标定：用金标集 calibrate 段的 Top-1 分数与真实分差，找最优 (绝对阈值, 分差)。

判定与 core/qa_engine.should_refuse 完全一致：top1 < abs_th 且 (top1 - top2) < margin。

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
from _eval_lib import evaluate_refusal_curve, load_golden, split_golden

# margin 候选网格：0.0 ~ 0.5，步长 0.05
MARGIN_GRID = [round(0.05 * i, 2) for i in range(11)]


class DegenerateMarginGrid(RuntimeError):
    """margin 维度退化：网格内不同取值的目标得分完全相同，无法由数据选出 margin。"""


def refused(top1: float, abs_th: float, margin: float, diff: float | None = None) -> bool:
    """拒答判定，与 core/qa_engine.should_refuse 保持一致：

        top1 < abs_th 且 (top1 - top2) < margin

    diff 为 Top-1 与 Top-2 的真实分差；无第二候选时按 qa_engine 的语义记 0.0。
    """
    if top1 >= abs_th:
        return False
    return (0.0 if diff is None else float(diff)) < margin


def _align_diffs(diffs, n: int) -> list[float | None]:
    """把分差序列对齐到样本数；缺失的样本按 None（无第二候选 → 0.0）处理。"""
    items = list(diffs or [])
    return (items + [None] * n)[:n]


def abs_grid(pos: list[float], neg: list[float], step: float = 0.01) -> list[float]:
    """abs_th 候选网格：覆盖 [min(0, 分数下界), max(1, 分数上界)]，步长 0.01。"""
    lo = min(list(pos) + list(neg) + [0.0])
    hi = max(list(pos) + list(neg) + [1.0])
    return [round(lo + step * i, 3) for i in range(int(round((hi - lo) / step)) + 1)]


def refusal_objective(
    pos: list[float],
    neg: list[float],
    abs_th: float,
    margin: float,
    pos_diff: list[float | None] | None = None,
    neg_diff: list[float | None] | None = None,
) -> float:
    """目标函数 = 正例不拒答率 + 负例拒答率（0 ~ 2，越大越好）。"""
    pd = _align_diffs(pos_diff, len(pos))
    nd = _align_diffs(neg_diff, len(neg))
    tp = sum(1 for s, d in zip(pos, pd) if not refused(s, abs_th, margin, d)) / max(len(pos), 1)
    tn = sum(1 for s, d in zip(neg, nd) if refused(s, abs_th, margin, d)) / max(len(neg), 1)
    return tp + tn


def margin_grid_profile(
    pos: list[float],
    neg: list[float],
    pos_diff: list[float | None] | None = None,
    neg_diff: list[float | None] | None = None,
    grid: list[float] | None = None,
) -> dict[float, float]:
    """每个 margin 取值在整张 abs_th 网格上的最优得分；用于退化检测与打印。"""
    margins = list(grid) if grid is not None else list(MARGIN_GRID)
    a_grid = abs_grid(pos, neg)
    return {
        m: max(refusal_objective(pos, neg, a, m, pos_diff, neg_diff) for a in a_grid) for m in margins
    }


def best_threshold(
    pos: list[float],
    neg: list[float],
    margin: float | None = None,
    pos_diff: list[float | None] | None = None,
    neg_diff: list[float | None] | None = None,
) -> tuple[float, float]:
    """在 abs_th × margin 网格上最大化 (正例不拒答率 + 负例拒答率)，返回 (abs_th, margin)。

    pos / neg 为正/负例的 Top-1 余弦；pos_diff / neg_diff 为对应的真实分差（Top-1 - Top-2），
    缺失（None）按 qa_engine 的语义记 0.0。

    若 margin 维度退化（网格内所有取值最优得分完全相同，或所有样本都没有真实分差，
    即判定退化成 `0.0 < margin`、与取值无关），说明 margin 无法由数据决定，此时抛
    DegenerateMarginGrid，绝不静默挑选网格上界（那等于关掉第二道拒答闸）。
    仅当显式传入单个 margin 时才不做退化检查。

    平局时优先取靠近分数区间中点的 abs_th；abs_th 相同时取更保守（更大）的 margin。
    """
    pos, neg = list(pos), list(neg)
    margins = list(MARGIN_GRID) if margin is None else [float(margin)]
    a_grid = abs_grid(pos, neg)
    mid = (a_grid[0] + a_grid[-1]) / 2.0

    best_score = -1.0
    best_abs, best_margin = a_grid[0], margins[0]
    for abs_th in a_grid:
        for m in margins:
            score = refusal_objective(pos, neg, abs_th, m, pos_diff, neg_diff)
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

    if len(margins) > 1:
        diffs = _align_diffs(pos_diff, len(pos)) + _align_diffs(neg_diff, len(neg))
        profile = margin_grid_profile(pos, neg, pos_diff, neg_diff, grid=margins)
        scores = list(profile.values())
        if scores and max(scores) - min(scores) <= 1e-9:
            raise DegenerateMarginGrid(
                f"margin 维度退化：{margins[0]} ~ {margins[-1]} 所有取值的最优得分都是 {scores[0]:.3f}，"
                "margin 取值完全无法由数据决定。"
                "常见原因：负例的分差普遍大于网格上界 0.5，或正负例在该 abs_th 附近完全不可分。"
            )
        if diffs and all(d is None for d in diffs):
            raise DegenerateMarginGrid(
                f"margin 维度退化：{len(diffs)} 个样本都没有 Top-1 - Top-2 分差（候选里没有第二名），"
                "判定退化成 `top1 < abs_th 且 0.0 < margin`，与 margin 取值无关——"
                "若照旧按平局规则取网格上界，等于关掉第二道拒答闸。"
                "请先用 evaluate_refusal_curve 拿到 *_diff，或显式传入单个 margin 只标定 abs_th。"
            )
    return best_abs, best_margin


def main() -> int:
    cfg = get_config()
    setup_logging(cfg.logs_dir)
    svc = Services(cfg)

    golden = load_golden()
    split = split_golden(golden)
    for w in split["warnings"]:
        print(f"⚠️ {w}")

    calib = split["calibrate"]
    hold = split["holdout"]
    print(
        f"标定数据（calibrate 段）：正例 {len(calib['positive'])}，负例 {len(calib['negative'])}"
        f"；holdout 段 正例 {len(hold['positive'])}、负例 {len(hold['negative'])} 不参与标定。"
    )
    if split["holdout_from_calibrate"]:
        print("⚠️ 没有独立的留出集：标定的阈值会在同一批样本上被评测，指标会偏乐观。")

    dist = evaluate_refusal_curve(svc.retriever, calib)
    pos, neg = dist["positive_top1"], dist["negative_top1"]

    print(f"正例 Top-1 分：{len(pos)} 个，均值 {sum(pos)/len(pos):.3f}" if pos else "无正例")
    print(f"负例 Top-1 分：{len(neg)} 个，均值 {sum(neg)/len(neg):.3f}" if neg else "无负例")

    if not pos or not neg:
        print("金标集缺少正例或负例，无法标定。")
        return 1

    profile = margin_grid_profile(pos, neg, dist["positive_diff"], dist["negative_diff"])
    print("\nmargin 网格得分（每个 margin 在 abs_th 网格上的最优值）：")
    for m, s in profile.items():
        print(f"  margin={m:.2f}  score={s:.3f}")
    best_score = max(profile.values())
    tied = [m for m, s in profile.items() if abs(s - best_score) <= 1e-9]
    if len(tied) > 1:
        print(f"  注：{len(tied)} 个 margin 取值并列最优（{tied[0]:.2f} ~ {tied[-1]:.2f}），平局规则取更保守的上界。")

    try:
        abs_th, margin = best_threshold(
            pos, neg, pos_diff=dist["positive_diff"], neg_diff=dist["negative_diff"]
        )
    except DegenerateMarginGrid as e:
        print(f"\n❌ {e}")
        print("已放弃输出阈值建议：拒绝给出没有数据支撑的 margin。")
        return 1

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
    return 0


if __name__ == "__main__":
    sys.exit(main())
