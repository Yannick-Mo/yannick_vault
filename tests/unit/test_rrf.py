"""RRF 融合与去重测试。"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from core.retriever import rrf_fuse


def test_rrf_prefers_ranked_high():
    dense = [(1, 0.9), (2, 0.8), (3, 0.7)]
    sparse = [(3, 1.0), (1, 0.5)]
    fused = rrf_fuse(dense, sparse, k=60)
    assert fused[0][0] == 1  # 双列表都有且排名高
    assert 2 in [cid for cid, _ in fused]
    assert 3 in [cid for cid, _ in fused]


def test_rrf_empty():
    assert rrf_fuse([], []) == []


def test_rrf_no_duplicate_ids():
    dense = [(1, 0.9), (2, 0.8)]
    sparse = [(2, 1.0), (1, 0.5)]
    ids = [cid for cid, _ in rrf_fuse(dense, sparse)]
    assert len(ids) == len(set(ids)) == 2
