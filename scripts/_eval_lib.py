"""评测公共逻辑：金标集加载/拆分/自检 + 检索指标计算。"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from config import get_config
from core.logging_setup import get_logger
from core.retriever import Hit

log = get_logger("eval")

# 指标窗口：recall@5 / recall@10 / ndcg@10 固定看前 10 条候选。
# top_k < 10 时 recall@10/ndcg@10 会静默退化成更小的窗口，调用方需按 windows 字段标注实际窗口。
MAX_WINDOW = 10
# 正例少于该数量时，指标没有统计意义，评估脚本应拒绝出成绩。
MIN_POSITIVE_SAMPLES = 5
# 占位模板特征词：命中即认为金标集还只是模板，不能用它出指标。
PLACEHOLDER_MARKERS = ("示例", "填写期望答案", "placeholder", "your_question", "todo", "xxx")


def load_golden(path: Path | None = None) -> dict:
    path = path or ROOT / "evals" / "golden_set.json"
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _section(golden: dict, key: str) -> dict:
    """归一化金标分段为 {"positive": [...], "negative": [...]}（允许直接写成正例数组）。"""
    raw = golden.get(key)
    if isinstance(raw, list):  # 该段直接写成正例数组
        raw = {"positive": raw}
    if not isinstance(raw, dict):
        raw = {}
    return {
        "positive": list(raw.get("positive") or []),
        "negative": list(raw.get("negative") or []),
    }


def _legacy_section(golden: dict) -> dict:
    """顶层 positive/negative（旧格式，未拆分留出集时的唯一数据源）。"""
    return {
        "positive": list(golden.get("positive") or []),
        "negative": list(golden.get("negative") or []),
    }


def _is_empty(section: dict) -> bool:
    return not section["positive"] and not section["negative"]


def split_golden(golden: dict) -> dict:
    """把金标集拆成 calibrate / holdout 两段，避免标定与评测共用同一批样本（指标过拟合）。

    返回 {"calibrate", "holdout", "has_split", "holdout_from_calibrate", "warnings"}。
    向后兼容：金标集没有 calibrate/holdout（或两段都为空）时，把顶层 positive/negative
    当作 calibrate 段，holdout 回退为同一份数据，并在 warnings 里显式提示「建议拆分留出集」。
    """
    warnings: list[str] = []
    raw_calib, raw_hold = _section(golden, "calibrate"), _section(golden, "holdout")
    legacy = _legacy_section(golden)
    has_split = not (_is_empty(raw_calib) and _is_empty(raw_hold))

    if not has_split:
        calibrate = legacy
        holdout = legacy
        warnings.append(
            "金标集未拆分 calibrate / holdout 两段：标定与评测共用同一批样本，指标会过拟合，建议拆分留出集。"
        )
        return {
            "calibrate": calibrate,
            "holdout": holdout,
            "has_split": False,
            "holdout_from_calibrate": True,
            "warnings": warnings,
        }

    if _is_empty(raw_calib):
        calibrate = legacy
        warnings.append("calibrate 段为空，已回退使用顶层 positive / negative。")
    else:
        calibrate = raw_calib

    if _is_empty(raw_hold):
        holdout = calibrate
        warnings.append(
            "holdout 段缺失或为空：本次评测回退使用 calibrate 段（与标定同源），指标会过拟合，请尽快补充留出集。"
        )
        holdout_from_calibrate = True
    else:
        holdout = raw_hold
        holdout_from_calibrate = False

    return {
        "calibrate": calibrate,
        "holdout": holdout,
        "has_split": True,
        "holdout_from_calibrate": holdout_from_calibrate,
        "warnings": warnings,
    }


def placeholder_reasons(golden: dict) -> list[str]:
    """检测金标集里的占位模板内容（模板问题、未填写的期望答案等）。"""
    reasons: list[str] = []
    for section in ("positive", "negative"):
        for i, item in enumerate(golden.get(section) or [], start=1):
            if isinstance(item, dict):
                text = " ".join(str(item.get(k) or "") for k in ("question", "expected_answer", "source_files"))
            else:
                text = str(item)
            low = text.lower()
            hit = next((m for m in PLACEHOLDER_MARKERS if m.lower() in low), None)
            if hit:
                reasons.append(f"{section}[{i}] 含占位特征词「{hit}」：{text.strip()[:60]}")
    return reasons


def validate_golden(golden: dict, min_positive: int = MIN_POSITIVE_SAMPLES) -> list[str]:
    """校验金标集是否可用于出指标；返回阻断性问题列表（空列表表示可评测）。

    样本量过小（正例 < min_positive）或命中占位模板时必须阻断：此时的指标没有意义，
    写成 last_report.json 会被当成基线，污染后续 diff。
    """
    problems: list[str] = []
    n_pos = len(golden.get("positive") or [])
    if n_pos == 0:
        problems.append("正例为 0：没有任何样本可算检索指标（指标会返回 None，不是 0 分）。")
    elif n_pos < min_positive:
        problems.append(f"正例过少（{n_pos} < {min_positive}）：样本量过小，指标无统计意义。")
    problems.extend(f"疑似占位模板：{r}" for r in placeholder_reasons(golden))
    return problems


def _is_hit(hit: Hit, source_files: list[str]) -> bool:
    name = (hit.file_name or "").lower()
    return any(name == s.lower() or s.lower() in name for s in source_files)


def ndcg_at_k(rel: list[float], k: int = MAX_WINDOW) -> float:
    """二值相关性下的 NDCG@k。

    IDCG 按「全部相关文档排在最前」的理想排序计算，即相关文档数为 1 时 NDCG 才恰好等于 1.0。
    旧实现把 IDCG 硬编码为「只有一个相关文档」的 1.0，多个相关文档时会算出 > 1 的 NDCG。
    """
    window = list(rel)[:k]
    dcg = sum(r / math.log2(i + 2) for i, r in enumerate(window))
    n_rel = min(int(sum(window)), k)
    idcg = sum(1.0 / math.log2(i + 2) for i in range(n_rel))
    return (dcg / idcg) if idcg else 0.0


def evaluate_retrieval(retriever, golden: dict, top_k: int = 10, cfg=None) -> dict:
    """计算 Recall@5 / Recall@10 / MRR / NDCG@10；负例拒答率读取 cfg.refusal。

    该维度没有任何样本时（正例 0 条 / 负例 0 条）对应指标返回 None 而不是 0.0，
    调用方无法把「没跑出结果」当成「跑出 0 分」。
    windows 字段记录每项指标实际使用的候选窗口（top_k < 10 时 recall@10 会退化）。
    """
    cfg = cfg or get_config()
    top_k = max(int(top_k), 1)

    positives = golden.get("positive", [])
    n = len(positives)
    rec5 = rec10 = mrr = ndcg = 0.0
    details: list[dict] = []

    for q in positives:
        hits = retriever.hybrid_search(q["question"], top_k=top_k)
        sources = q.get("source_files", [])
        rel = [1 if _is_hit(h, sources) else 0 for h in hits[:MAX_WINDOW]]
        r5 = any(rel[:5])
        r10 = any(rel[:MAX_WINDOW])
        rec5 += int(r5)
        rec10 += int(r10)

        first = next((i for i, r in enumerate(rel) if r), None)
        mrr += 1.0 / (first + 1) if first is not None else 0.0
        ndcg += ndcg_at_k(rel, MAX_WINDOW)

        details.append(
            {"question": q["question"], "hit@10": r10, "top1_score": round(hits[0].cosine, 3) if hits else None}
        )

    neg = golden.get("negative", [])
    abs_th = cfg.refusal.get("absolute_threshold", 0.62)
    margin = cfg.refusal.get("margin", 0.10)
    neg_refused = 0
    for q in neg:
        hits = retriever.hybrid_search(q, top_k=5)
        top1 = hits[0].cosine if hits else 0.0
        refused = (not hits) or (top1 < abs_th and (len(hits) < 2 or (hits[0].cosine - hits[1].cosine) < margin))
        neg_refused += int(refused)

    return {
        "n_positive": n,
        "n_negative": len(neg),
        "top_k": top_k,
        "windows": {
            "recall@5": min(top_k, 5),
            "recall@10": min(top_k, MAX_WINDOW),
            "ndcg@10": min(top_k, MAX_WINDOW),
        },
        "recall@5": (rec5 / n) if n else None,
        "recall@10": (rec10 / n) if n else None,
        "mrr": (mrr / n) if n else None,
        "ndcg@10": (ndcg / n) if n else None,
        "negative_refusal_rate": (neg_refused / len(neg)) if neg else None,
        "details": details,
    }


def _top2(hits: list[Hit]) -> float | None:
    """第二候选的 cosine；没有第二候选时返回 None（与「0 分」区分开）。"""
    return hits[1].cosine if len(hits) > 1 else None


def _diff(top1: float, top2: float | None) -> float:
    """Top-1 与 Top-2 的分差；无第二候选时按 qa_engine.should_refuse 的语义取 0.0。"""
    return top1 - top2 if top2 is not None else 0.0


def evaluate_refusal_curve(retriever, golden: dict, top_k: int = 5) -> dict:
    """给 calibrate.py 用：收集正/负例 Top-1/Top-2 置信度(cosine) 与真实分差。

    diff = Top-1 - Top-2，与 qa_engine.should_refuse 的 diff 语义一致；
    无第二候选时 diff 记 0.0（qa_engine 同样按 0.0 处理），同时在 *_top2 里保留 None 以便区分。
    无任何命中的样本按 0.0 计入（旧实现直接丢弃，会让标定看到比实际更好的分布）。
    """
    pos_scores, neg_scores = [], []
    pos_top2, neg_top2 = [], []

    for q in golden.get("positive", []):
        hits = retriever.hybrid_search(q["question"], top_k=max(top_k, 2))
        top1 = hits[0].cosine if hits else 0.0
        pos_scores.append(top1)
        pos_top2.append(_top2(hits))

    for q in golden.get("negative", []):
        hits = retriever.hybrid_search(q, top_k=max(top_k, 2))
        top1 = hits[0].cosine if hits else 0.0
        neg_scores.append(top1)
        neg_top2.append(_top2(hits))

    return {
        "positive_top1": pos_scores,
        "negative_top1": neg_scores,
        "positive_top2": pos_top2,
        "negative_top2": neg_top2,
        "positive_diff": [_diff(a, b) for a, b in zip(pos_scores, pos_top2)],
        "negative_diff": [_diff(a, b) for a, b in zip(neg_scores, neg_top2)],
    }
