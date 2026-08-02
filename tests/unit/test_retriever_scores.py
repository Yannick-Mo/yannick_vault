"""分数体系重构测试：cosine 置信度 / RRF score 排序解耦 + file_names 稀疏端过滤。"""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import numpy as np
import pytest

from config import Config
from core import qa_engine
from core.db import Chunk
from core.qa_engine import QAEngine
from core.retriever import Hit
from core.services import Services
from providers.base import register_embedding

# 日志写到系统临时目录，避免 Windows 上文件句柄锁住 pytest tmp_path
_LOG_DIR = Path(tempfile.gettempdir()) / "yannick_vault_test_logs"


@register_embedding("test_embed")
class _TestEmbedding:
    name = "test_embed"
    normalize = True
    dim = 16

    def __init__(self, **kwargs) -> None:
        self.dim = kwargs.get("dim", 16)

    def embed(self, texts: list[str], batch_size: int = 64) -> list[list[float]]:
        def vec(t: str) -> list[float]:
            v = np.zeros(16, dtype=np.float32)
            for i, ch in enumerate(t):
                v[i % 16] += ord(ch)
            n = np.linalg.norm(v)
            return (v / n).tolist() if n else v.tolist()

        return [vec(t) for t in texts]


@pytest.fixture(scope="module")
def svc(tmp_path_factory):
    """假 Embedding + rerank=none + use_rerank=true（复现原 bug 场景）。"""
    tmp = tmp_path_factory.mktemp("score")
    cfg = Config()
    cfg._paths.update(
        raw_dir=str(tmp / "raw"),
        chroma_dir=str(tmp / "chroma"),
        db_path=str(tmp / "data" / "test.db"),
        logs_dir=str(_LOG_DIR),
    )
    cfg.embedding.update({"provider": "test_embed", "dim": 16, "batch_size": 8})
    cfg.rerank.update({"provider": "none"})
    cfg.ingest.update({"workers": 1})
    # use_rerank 保持 true，refusal 阈值沿用 settings.yaml 默认 0.62
    cfg.retrieval.update({"use_rerank": True})
    cfg.ensure_dirs()
    s = Services(cfg)

    raw = Path(cfg.raw_dir)
    (raw / "文件A名.md").write_text("目标词共同词", encoding="utf-8")
    (raw / "文件B名.md").write_text("共同词其他", encoding="utf-8")
    # 填充文件：放大 BM25 语料，避免检索词出现在全部块里导致负 IDF 被筛掉
    (raw / "填充一.md").write_text("机器学习深度学习神经网络数据训练推理模型参数梯度优化损失函数", encoding="utf-8")
    (raw / "填充二.md").write_text("历史考古地理天文物理化学材料能源环境生态气候海洋冰川", encoding="utf-8")
    (raw / "填充三.md").write_text("市场营销品牌广告渠道零售电商物流仓储供应链库存订单", encoding="utf-8")
    paths = list(raw.glob("*.md"))
    results = s.ingest.ingest_paths(paths)
    assert all(r["status"] == "indexed" for r in results), results

    yield s
    s.db.close()


def test_noreank_not_refused_with_cosine(svc):
    hits = svc.retriever.hybrid_search("目标词")
    assert hits
    assert hits[0].score < 0.1  # RRF 量级（约 1/(60+rank)），而非 0~1
    assert hits[0].cosine > 0.5  # 余弦置信度足够高

    qa = QAEngine(svc.cfg, svc.db, svc.retriever, None)
    refused, reason = qa.should_refuse(hits)
    assert (refused, reason) == (False, "")


def test_file_name_filter_limits_results(svc):
    # 全名过滤（dense $in 精确匹配 + 稀疏端后过滤）
    hits = svc.retriever.hybrid_search("共同词", filters={"file_names": ["文件A名.md"]})
    assert hits
    assert all(h.file_name == "文件A名.md" for h in hits)

    # 基底名子串匹配
    hits_sub = svc.retriever.hybrid_search("共同词", filters={"file_names": ["文件A名"]})
    assert hits_sub
    assert all(h.file_name == "文件A名.md" for h in hits_sub)

    # 不存在的文件名 → 解析后 allowed 为空 → 直接返回 []
    assert svc.retriever.hybrid_search("共同词", filters={"file_names": ["不存在.md"]}) == []


def test_merge_hits_keeps_max_cosine():
    leaf = Chunk(id=1, doc_id=1, parent_id=None, index=0, text="t")
    h1 = Hit(
        chunk_id=1, doc_id=1, file_name="a.md", page=None, chunk_index=0,
        score=0.9, leaf=leaf, parent=None, cosine=0.3,
    )
    h2 = Hit(
        chunk_id=1, doc_id=1, file_name="a.md", page=None, chunk_index=0,
        score=0.4, leaf=leaf, parent=None, cosine=0.8,
    )
    merged = qa_engine._merge_hits([h1, h2])
    assert len(merged) == 1
    assert merged[0].score == 0.9
    assert merged[0].cosine == 0.8


def test_should_refuse_uses_cosine():
    class _Cfg:
        refusal = {"absolute_threshold": 0.62, "margin": 0.10}

    qa = QAEngine(_Cfg(), None, None, None)

    def mk(cid: int, cosine: float, score: float = 0.02) -> Hit:
        leaf = Chunk(id=cid, doc_id=1, parent_id=None, index=0, text="t")
        return Hit(
            chunk_id=cid, doc_id=1, file_name="f.md", page=None, chunk_index=0,
            score=score, leaf=leaf, parent=None, cosine=cosine,
        )

    # 高余弦 → 不拒答（即使 RRF score 极低）
    assert qa.should_refuse([mk(1, 0.80), mk(2, 0.70)]) == (False, "")
    # 低余弦且分差 < margin → 拒答
    refused, reason = qa.should_refuse([mk(1, 0.30), mk(2, 0.25)])
    assert refused is True
    assert "余弦" in reason
    # 低余弦但分差 ≥ margin → 不拒答
    assert qa.should_refuse([mk(1, 0.30), mk(2, 0.10)]) == (False, "")
    # 无命中 → 拒答
    assert qa.should_refuse([])[0] is True


def test_confidence_reranker_feeds_cosine(svc):
    """真实重排（confidence_scores=True）时，Hit.cosine 取重排分而非 dense 余弦。"""
    from providers.rerank.jina_rerank import NoopReranker

    class FakeConfReranker:
        name = "fake_conf"
        confidence_scores = True

        def __init__(self, **kwargs):
            pass

        def rerank(self, query, candidates, top_k=5):
            # 保持候选顺序，返回 0.9 级别的置信度分数
            return [(i, 0.9 - i * 0.05) for i in range(min(top_k, len(candidates)))]

    r = svc.retriever
    saved = r.reranker
    try:
        r.reranker = NoopReranker()  # 先用直通重排，cosine 来自 dense
        hits_noop = r.hybrid_search("目标词", use_rerank=True)
        assert hits_noop
        assert hits_noop[0].cosine == pytest.approx(hits_noop[0].score, rel=0.5) or hits_noop[0].cosine > 0.3

        r.reranker = FakeConfReranker()  # 置信度重排 → cosine 取重排分
        hits_conf = r.hybrid_search("目标词", use_rerank=True)
        assert hits_conf
        assert hits_conf[0].cosine == pytest.approx(0.9, abs=0.06), hits_conf[0].cosine
    finally:
        r.reranker = saved


def test_build_context_respects_budget():
    from core.qa_engine import QAEngine

    class _Cfg:
        chat = {"max_context_chars": 120}
        refusal = {"absolute_threshold": 0.62, "margin": 0.10}

    qa = QAEngine(_Cfg(), None, None, None)
    leaf = Chunk(id=1, doc_id=1, parent_id=None, index=0, text="x" * 200)
    hits = [
        Hit(chunk_id=i, doc_id=1, file_name=f"f{i}.md", page=None, chunk_index=0,
            score=0.9, leaf=leaf, parent=None, cosine=0.9)
        for i in range(1, 6)
    ]
    context, citations = qa._build_context(hits)
    assert len(context) <= 120 + 200, f"上下文超预算: {len(context)}"
    assert len(citations) < len(hits), "预算不足时应减少引用条数而非硬截断"
    # 引用与上下文一致：id 从 1 连续编号
    assert [c["id"] for c in citations] == list(range(1, len(citations) + 1))
