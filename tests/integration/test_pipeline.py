"""端到端管线测试：假 Embedding/LLM，验证 摄入→索引→检索→RAG→拒答。"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import numpy as np

from config import Config
from core.logging_setup import setup_logging
from core.services import Services
from providers.base import register_embedding, register_llm

FIXTURES = Path(__file__).resolve().parent.parent / "fixtures"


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


@register_llm("test_llm")
class _TestLLM:
    name = "test_llm"

    def __init__(self, **kwargs) -> None:
        pass

    def complete(self, prompt, history=None, stream=True, **kwargs):
        if "同义/扩展" in prompt:
            answer = "混合检索是什么 混合检索如何实现"
        else:
            answer = "基于【参考资料】，答案是混合检索结合向量与关键词，并用 RRF 融合 [1]。"
        if stream:
            return iter(answer.split("。"))
        return answer


def _make_cfg(tmp_path) -> Config:
    cfg = Config()
    cfg._paths.update(
        raw_dir=str(tmp_path / "raw"),
        chroma_dir=str(tmp_path / "chroma"),
        db_path=str(tmp_path / "data" / "test.db"),
        logs_dir=str(tmp_path / "logs"),
    )
    cfg.embedding.update({"provider": "test_embed", "dim": 16, "batch_size": 8})
    cfg.rerank.update({"provider": "none"})
    cfg.llm.update({"provider": "test_llm"})
    cfg.ingest.update({"workers": 1})
    cfg.retrieval.update({"use_rerank": True, "query_rewrite_threshold": 0.0})
    cfg.refusal.update({"absolute_threshold": 0.0, "margin": 0.0})
    return cfg


def test_full_pipeline(tmp_path):
    cfg = _make_cfg(tmp_path)
    setup_logging(cfg.logs_dir)
    cfg.ensure_dirs()
    svc = Services(cfg)

    files = list(FIXTURES.iterdir())
    results = svc.ingest.ingest_paths(files)
    assert all(r["status"] == "indexed" for r in results), results
    assert svc.db.stats()["files"].get("indexed") == len(files)
    assert svc.indexer.count() > 0

    # 检索
    hits = svc.retriever.hybrid_search("什么是混合检索", top_k=5)
    assert hits, "检索应返回结果"
    assert all(h.file_name for h in hits)

    # 检索命中包含关键词匹配的内容（含 sample.md 或 sample.txt）
    assert any("混合检索" in h.leaf.text or "混合检索" in (h.parent.text if h.parent else "") for h in hits)

    # 父块存在
    assert any(h.parent is not None for h in hits)

    # RAG 问答
    result = svc.qa.answer("什么是混合检索")
    assert not result.refused
    assert result.answer
    assert result.citations, "应带引用"
    assert result.citations[0]["file_name"]

    # 拒绝：不相关内容应拒答或至少不报错
    result2 = svc.qa.answer("量子引力理论的最新进展是什么")
    assert result2.refused or result2.answer

    # 流式
    chunks = list(svc.qa.answer_stream("什么是混合检索"))
    assert chunks, "流式应产出内容"
    svc.db.close()


def test_agent_chat_single_user_message(tmp_path):
    """回归：agent.chat 不再抛 TypeError（方法遮蔽），且用户消息只存一次。"""
    cfg = _make_cfg(tmp_path)
    cfg.ensure_dirs()
    svc = Services(cfg)
    try:
        files = list(FIXTURES.iterdir())
        assert all(r["status"] == "indexed" for r in svc.ingest.ingest_paths(files))

        sid = svc.chat.create("回归")
        svc.chat.save_user(sid, "什么是混合检索")  # app.py 在调用 agent.chat 前已保存
        events = list(svc.agent.chat(sid, "什么是混合检索", web_search=False))
        kinds = [k for k, _ in events]
        assert "delta" in kinds and "result" in kinds, f"事件流异常: {kinds}"
        result = events[-1][1]
        assert result.answer and not result.refused

        msgs = svc.chat.get_history(sid)
        users = [m for m in msgs if m["role"] == "user"]
        assistants = [m for m in msgs if m["role"] == "assistant"]
        assert len(users) == 1, f"用户消息应只存 1 条，实际 {len(users)}"
        assert len(assistants) == 1, f"助手消息应只存 1 条，实际 {len(assistants)}"
    finally:
        svc.db.close()
