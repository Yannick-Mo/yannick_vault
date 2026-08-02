"""评测公共逻辑：金标集加载 + 检索指标计算。"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from config import get_config
from core.logging_setup import get_logger
from core.retriever import Hit

log = get_logger("eval")


def load_golden(path: Path | None = None) -> dict:
    path = path or ROOT / "evals" / "golden_set.json"
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _is_hit(hit: Hit, source_files: list[str]) -> bool:
    name = (hit.file_name or "").lower()
    return any(name == s.lower() or s.lower() in name for s in source_files)


def evaluate_retrieval(retriever, golden: dict, top_k: int = 10, cfg=None) -> dict:
    """计算 Recall@5 / Recall@10 / MRR / NDCG@10；负例拒答率读取 cfg.refusal。"""
    import math

    cfg = cfg or get_config()

    positives = golden.get("positive", [])
    n = len(positives)
    rec5 = rec10 = mrr = ndcg = 0.0
    details: list[dict] = []

    for q in positives:
        hits = retriever.hybrid_search(q["question"], top_k=top_k)
        sources = q.get("source_files", [])
        rel = [_is_hit(h, sources) for h in hits[:10]]
        r5 = any(rel[:5])
        r10 = any(rel[:10])
        rec5 += int(r5)
        rec10 += int(r10)

        first = next((i for i, r in enumerate(rel) if r), None)
        mrr += 1.0 / (first + 1) if first is not None else 0.0

        dcg = sum(rel[i] / math.log2(i + 2) for i in range(min(len(rel), 10)))
        idcg = 1.0 / math.log2(2) if any(rel[:10]) else 0.0
        ndcg += (dcg / idcg) if idcg else 0.0

        details.append({"question": q["question"], "hit@10": r10, "top1_score": round(hits[0].cosine, 3) if hits else None})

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
        "recall@5": rec5 / n if n else 0.0,
        "recall@10": rec10 / n if n else 0.0,
        "mrr": mrr / n if n else 0.0,
        "ndcg@10": ndcg / n if n else 0.0,
        "negative_refusal_rate": neg_refused / len(neg) if neg else 0.0,
        "details": details,
    }


def evaluate_refusal_curve(retriever, golden: dict) -> dict:
    """给 calibrate.py 用：收集正/负例 Top-1 置信度(cosine) 分布。"""
    pos_scores, neg_scores = [], []
    for q in golden.get("positive", []):
        hits = retriever.hybrid_search(q["question"], top_k=5)
        if hits:
            pos_scores.append(hits[0].cosine)
    for q in golden.get("negative", []):
        hits = retriever.hybrid_search(q, top_k=5)
        neg_scores.append(hits[0].cosine if hits else 0.0)
    return {"positive_top1": pos_scores, "negative_top1": neg_scores}
