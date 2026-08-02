"""评测/标定纯函数单测：拒答阈值读配置、cosine 置信度、标定网格搜索。

依赖 core.retriever.Hit 新增的 cosine 字段（并行任务落盘后由主任务统一跑全量）。
"""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from core.db import Chunk
from core.retriever import Hit
from _eval_lib import evaluate_retrieval
from calibrate import best_threshold


def _make_hit(cosine: float, score: float = 0.0, file_name: str = "doc.pdf", idx: int = 1) -> Hit:
    """构造带 cosine 置信度的 Hit（兼容字段尚未落盘的中间态）。"""
    leaf = Chunk(id=idx, doc_id=1, parent_id=None, index=0, text="x")
    base = dict(
        chunk_id=idx,
        doc_id=1,
        file_name=file_name,
        page=1,
        chunk_index=0,
        score=score,
        leaf=leaf,
        parent=None,
    )
    try:
        return Hit(**base, cosine=cosine)
    except TypeError:  # Hit 尚无 cosine 字段时退化为实例属性
        hit = Hit(**base)
        hit.cosine = cosine
        return hit


class _FakeRetriever:
    def __init__(self, hits: list[Hit]) -> None:
        self._hits = hits

    def hybrid_search(self, query: str, top_k: int = 10, **kwargs) -> list[Hit]:
        return self._hits


def _cfg(absolute_threshold: float, margin: float = 0.10) -> SimpleNamespace:
    return SimpleNamespace(refusal={"absolute_threshold": absolute_threshold, "margin": margin})


def test_negative_refusal_uses_cfg_thresholds():
    """同一批负例 hits，拒答率跟随 cfg.refusal 的阈值，而非硬编码 0.62。"""
    hits = [_make_hit(cosine=0.50), _make_hit(cosine=0.45, idx=2)]
    retriever = _FakeRetriever(hits)
    golden = {"positive": [], "negative": ["知识库中不存在的问题 A"]}

    low = evaluate_retrieval(retriever, golden, cfg=_cfg(absolute_threshold=0.3, margin=0.10))
    assert low["negative_refusal_rate"] == 0.0  # 0.50 >= 0.3 不拒

    high = evaluate_retrieval(retriever, golden, cfg=_cfg(absolute_threshold=0.9, margin=0.10))
    assert high["negative_refusal_rate"] == 1.0  # 0.50 < 0.9 且 分差 0.05 < margin


def test_calibrate_finds_good_threshold():
    """明显可分的数据：最优 abs_th 落在正/负例之间。"""
    pos = [0.80, 0.85, 0.90]
    neg = [0.10, 0.20, 0.30]
    abs_th, margin = best_threshold(pos, neg)
    assert 0.4 <= abs_th <= 0.7
    assert margin > 0.0


def test_calibrate_considers_margin():
    """Top-1 相同、分差为 0 的边界：margin 参与拒答判定。"""
    pos = [0.5]
    neg = [0.5]
    abs_th, margin = best_threshold(pos, neg)
    assert abs(abs_th - 0.5) < 0.02
    assert margin > 0.0  # 平局解选择更保守（更大）的 margin

    _, m0 = best_threshold(pos, neg, margin=0.0)
    assert m0 == 0.0

    # 同一 Top-1=0.49、abs_th=0.51、分差 0.01：
    # margin=0 时分差条件（diff < 0）永不成立 → 不拒；
    # margin=0.10 时 diff 0.01 < 0.10 → 拒。
    retriever = _FakeRetriever([_make_hit(cosine=0.49), _make_hit(cosine=0.48, idx=2)])
    golden = {"positive": [], "negative": ["边界问题"]}
    rate_no_margin = evaluate_retrieval(retriever, golden, cfg=_cfg(0.51, margin=0.0))["negative_refusal_rate"]
    rate_with_margin = evaluate_retrieval(retriever, golden, cfg=_cfg(0.51, margin=0.10))["negative_refusal_rate"]
    assert rate_no_margin == 0.0
    assert rate_with_margin == 1.0
