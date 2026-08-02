"""AgentLoop（ReAct 循环）单元测试：工具调用、意图分流、澄清、护栏、轮数上限。"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import numpy as np

from config import Config
from core import db as db_mod
from core.agent_loop import AgentLoop
from core.db import Chunk
from core.logging_setup import setup_logging
from core.retriever import Hit
from core.services import Services
from providers.base import register_embedding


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


class _ScriptedToolLLM:
    """脚本化工具 LLM：首轮返回 tool_calls，之后返回内容。"""

    name = "scripted_llm"
    supports_tools = True

    def __init__(self, first_tool="search_kb", first_args=None, intent="knowledge_qa",
                 final="答案是混合检索结合向量与关键词 [1]。", always_tool=False):
        self.first_tool = first_tool
        self.first_args = first_args or {"query": "什么是混合检索", "top_k": 3}
        self.intent = intent
        self.final = final
        self.always_tool = always_tool
        self.turns = 0

    def complete(self, prompt, history=None, stream=True, **kwargs):
        if "意图" in prompt:
            return self.intent
        if "追问" in prompt:
            return "请补充说明具体想针对哪个文档？"
        return "（直接回答）"

    def chat(self, messages, tools=None, stream=True, **kwargs):
        self.turns += 1
        def gen():
            if self.always_tool or self.turns == 1:
                yield {
                    "type": "tool_calls",
                    "tool_calls": [
                        {"id": "c1", "type": "function",
                         "function": {"name": self.first_tool, "arguments": json.dumps(self.first_args)}}
                    ],
                }
            else:
                yield {"type": "delta", "text": self.final}
        return gen()


class _FakeRetriever:
    def __init__(self, hits=None):
        self._hits = hits or []

    def hybrid_search(self, query, top_k=5, filters=None):
        return self._hits[:top_k]


def _make_hit(cosine: float, file_name: str = "sample.md", text: str = "混合检索结合向量与关键词") -> Hit:
    leaf = Chunk(id=1, doc_id=1, parent_id=None, index=0, text=text)
    parent = Chunk(id=2, doc_id=1, parent_id=None, index=1, text=f"【章】\n{text}")
    return Hit(
        chunk_id=1, doc_id=1, file_name=file_name, page=1, chunk_index=0,
        score=0.9, leaf=leaf, parent=parent, cosine=cosine,
    )


def _services(tmp_path) -> Services:
    cfg = Config()
    cfg._paths.update(
        raw_dir=str(tmp_path / "raw"),
        chroma_dir=str(tmp_path / "chroma"),
        db_path=str(tmp_path / "data" / "test.db"),
        logs_dir=str(tmp_path / "logs"),
        notes_dir=str(tmp_path / "notes"),
    )
    cfg.embedding.update({"provider": "test_embed", "dim": 16, "batch_size": 8})
    cfg.rerank.update({"provider": "none"})
    cfg.agent.update({"enabled": True, "max_rounds": 3})
    cfg.ensure_dirs()
    setup_logging(cfg.logs_dir)
    return Services(cfg)


def _loop(svc, retriever, llm) -> AgentLoop:
    return AgentLoop(svc.cfg, svc.db, retriever, llm, svc.indexer, svc.ingest)


def _collect(loop, *args, **kw) -> tuple[list, dict]:
    events = list(loop.run(*args, **kw))
    kinds = [k for k, _ in events]
    result = events[-1][1] if events and events[-1][0] == "result" else None
    return kinds, result


def test_react_loop_tool_then_answer(tmp_path):
    svc = _services(tmp_path)
    try:
        llm = _ScriptedToolLLM()
        loop = _loop(svc, _FakeRetriever([_make_hit(0.85)]), llm)
        kinds, result = _collect(loop, "什么是混合检索")
        assert "tool" in kinds and "delta" in kinds
        assert result is not None
        assert not result.refused
        assert result.used_tools
        assert result.answer
        assert result.citations and result.citations[0]["file_name"] == "sample.md"
    finally:
        svc.db.close()


def test_react_loop_events_are_ordered(tmp_path):
    svc = _services(tmp_path)
    try:
        llm = _ScriptedToolLLM()
        loop = _loop(svc, _FakeRetriever([_make_hit(0.85)]), llm)
        events = list(loop.run("什么是混合检索"))
        kinds = [k for k, _ in events]
        assert kinds[-1] == "result"
        assert kinds.count("tool") >= 1
        tool_event = events[kinds.index("tool")][1]
        assert tool_event["name"] == "search_kb"
        assert "query" in tool_event["args"]
    finally:
        svc.db.close()


def test_intent_chat_skips_tools(tmp_path):
    svc = _services(tmp_path)
    try:
        llm = _ScriptedToolLLM(intent="chat")
        loop = _loop(svc, _FakeRetriever([_make_hit(0.85)]), llm)
        kinds, result = _collect(loop, "你好")
        assert "tool" not in kinds
        assert result is not None and result.answer
        assert not result.used_tools
    finally:
        svc.db.close()


def test_intent_clarify_asks_back(tmp_path):
    svc = _services(tmp_path)
    try:
        llm = _ScriptedToolLLM(intent="clarify")
        loop = _loop(svc, _FakeRetriever(), llm)
        kinds, result = _collect(loop, "总结一下")
        assert "tool" not in kinds
        assert result is not None and result.clarify
        assert result.answer  # 追问文本
    finally:
        svc.db.close()


def test_grounding_guardrail_refuses_low_confidence(tmp_path):
    svc = _services(tmp_path)
    try:
        svc.cfg.refusal.update({"absolute_threshold": 0.62, "margin": 0.10})
        llm = _ScriptedToolLLM()
        loop = _loop(svc, _FakeRetriever([_make_hit(0.30), _make_hit(0.25)]), llm)
        kinds, result = _collect(loop, "一个知识库里不存在的问题")
        assert result is not None and result.refused
        assert "拒答" in result.refuse_reason or result.refuse_reason
    finally:
        svc.db.close()


def test_grounding_guardrail_refuses_when_search_has_no_hits(tmp_path):
    svc = _services(tmp_path)
    try:
        svc.cfg.refusal.update({"absolute_threshold": 0.62, "margin": 0.10})
        llm = _ScriptedToolLLM()
        loop = _loop(svc, _FakeRetriever([]), llm)
        kinds, result = _collect(loop, "知识库里完全没有的问题")
        assert result is not None and result.refused
        assert "未找到" in result.refuse_reason
    finally:
        svc.db.close()


def test_max_rounds_stops_loop(tmp_path):
    svc = _services(tmp_path)
    try:
        llm = _ScriptedToolLLM(always_tool=True)
        loop = _loop(svc, _FakeRetriever([_make_hit(0.85)]), llm)
        events = list(loop.run("无限调用问题"))
        kinds = [k for k, _ in events]
        assert kinds[-1] == "result"
        assert kinds.count("tool") == 3  # max_rounds=3，不无限循环
        result = events[-1][1]
        assert result is not None and result.answer
    finally:
        svc.db.close()


def test_web_fallback_tool_marked_used(tmp_path, monkeypatch):
    svc = _services(tmp_path)
    try:
        svc.cfg.web_search.update({"enabled": True})
        # 避免真实联网：注入假 DDGS
        class _FakeDDGS:
            def __init__(self, *a, **kw): pass
            def __enter__(self): return self
            def __exit__(self, *a): return False
            def text(self, query, max_results=5):
                return [{"title": "示例标题", "body": "示例摘要", "href": "https://example.com"}]
        monkeypatch.setattr("duckduckgo_search.DDGS", _FakeDDGS)

        llm = _ScriptedToolLLM(first_tool="web_search", first_args={"query": "最新进展"})
        loop = _loop(svc, _FakeRetriever(), llm)
        events = list(loop.run("知识库没有的最新进展", web_search_enabled=True))
        kinds = [k for k, _ in events]
        assert "tool" in kinds
        tool_event = events[kinds.index("tool")][1]
        assert tool_event["name"] == "web_search"
        result = events[-1][1]
        assert result is not None and result.used_web
    finally:
        svc.db.close()
