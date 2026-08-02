"""端到端 Agent 特性测试：真实摄入 + 工具 LLM 驱动的 ReAct 循环 + 管理操作确认。"""
from __future__ import annotations

import json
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


@register_llm("tool_llm")
class _ToolLLM:
    """脚本化：首轮调工具，之后直接回答。"""

    name = "tool_llm"
    supports_tools = True

    def __init__(self, **kwargs) -> None:
        self.first_tool = kwargs.pop("first_tool", "search_kb")
        self.first_args = kwargs.pop("first_args", None)
        self.intent = kwargs.pop("intent", "knowledge_qa")
        self.final = kwargs.pop("final", "基于知识库，答案是混合检索结合向量与关键词 [1]。")
        self.turns = 0

    def complete(self, prompt, history=None, stream=True, **kwargs):
        if "意图" in prompt:
            return self.intent
        if "追问" in prompt:
            return "请补充说明具体文档。"
        return "（直接回答）"

    def chat(self, messages, tools=None, stream=True, **kwargs):
        self.turns += 1
        def gen():
            if self.turns == 1:
                yield {
                    "type": "tool_calls",
                    "tool_calls": [
                        {"id": "c1", "type": "function",
                         "function": {"name": self.first_tool,
                                      "arguments": json.dumps(self.first_args or {"query": "什么是混合检索", "top_k": 3})}}
                    ],
                }
            else:
                yield {"type": "delta", "text": self.final}
        return gen()


def _make_cfg(tmp_path, llm_kwargs: dict | None = None) -> Config:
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
    cfg.ingest.update({"workers": 1})
    cfg.agent.update({"enabled": True, "max_rounds": 5})
    cfg.refusal.update({"absolute_threshold": 0.0, "margin": 0.0})
    cfg.llm.update({"provider": "tool_llm", **(llm_kwargs or {})})
    return cfg


def _ingest(svc) -> None:
    files = list(FIXTURES.iterdir())
    results = svc.ingest.ingest_paths(files)
    assert all(r["status"] == "indexed" for r in results), results


def test_agent_chat_uses_tools_and_saves_history(tmp_path):
    cfg = _make_cfg(tmp_path)
    cfg.ensure_dirs()
    svc = Services(cfg)
    try:
        _ingest(svc)
        sid = svc.chat.create("agent 测试")
        svc.chat.save_user(sid, "什么是混合检索")

        events = list(svc.agent.chat(sid, "什么是混合检索", agent_mode=True))
        kinds = [k for k, _ in events]
        assert "tool" in kinds and "delta" in kinds and "result" in kinds
        result = events[-1][1]
        assert result.used_tools and not result.refused
        assert result.citations, "Agent 回答应带引用"
        assert result.citations[0]["file_name"]

        # 助手消息已保存到历史
        msgs = svc.chat.get_history(sid)
        assert len([m for m in msgs if m["role"] == "assistant"]) == 1
    finally:
        svc.db.close()


def test_agent_admin_delete_requires_confirm(tmp_path):
    cfg = _make_cfg(tmp_path, {"first_tool": "kb_admin", "first_args": {"action": "delete", "file_name": "sample.md"}})
    cfg.ensure_dirs()
    svc = Services(cfg)
    try:
        _ingest(svc)
        sid = svc.chat.create("删除测试")
        svc.chat.save_user(sid, "把 sample.md 删掉")

        events = list(svc.agent.chat(sid, "把 sample.md 删掉", agent_mode=True))
        kinds = [k for k, _ in events]
        result = events[-1][1]
        assert result.clarify, "删除应返回确认请求"
        assert "需确认" in result.answer
        # 文件未被删除
        files = svc.db.list_files()
        assert any(getattr(f, "source_name", None) or f.name == "sample.md" for f in files)

        # 用户确认后执行
        svc.chat.save_user(sid, "确认")
        events2 = list(svc.agent.chat(sid, "确认", agent_mode=True))
        result2 = events2[-1][1]
        assert "已删除" in result2.answer
        assert not any(getattr(f, "source_name", None) or f.name == "sample.md" for f in svc.db.list_files())
    finally:
        svc.db.close()


def test_agent_mode_off_falls_back_to_classic(tmp_path):
    cfg = _make_cfg(tmp_path)
    cfg.ensure_dirs()
    svc = Services(cfg)
    try:
        _ingest(svc)
        sid = svc.chat.create("经典模式")
        svc.chat.save_user(sid, "什么是混合检索")
        events = list(svc.agent.chat(sid, "什么是混合检索", agent_mode=False))
        kinds = [k for k, _ in events]
        assert "tool" not in kinds
        assert "delta" in kinds and "result" in kinds
        result = events[-1][1]
        assert result.answer and not result.used_tools
    finally:
        svc.db.close()


def test_agent_confirm_flow_ignores_negation_then_confirms(tmp_path):
    cfg = _make_cfg(tmp_path, {"first_tool": "kb_admin", "first_args": {"action": "delete", "file_name": "sample.md"}})
    cfg.ensure_dirs()
    svc = Services(cfg)
    try:
        _ingest(svc)
        sid = svc.chat.create("确认流")
        svc.chat.save_user(sid, "把 sample.md 删掉")
        list(svc.agent.chat(sid, "把 sample.md 删掉", agent_mode=True))
        assert any(getattr(f, "source_name", None) or f.name == "sample.md" for f in svc.db.list_files())

        # 含否定词的回复不会触发删除，且取消挂起的删除
        svc.chat.save_user(sid, "不确定，先别删")
        list(svc.agent.chat(sid, "不确定，先别删", agent_mode=True))
        assert any(getattr(f, "source_name", None) or f.name == "sample.md" for f in svc.db.list_files())

        # 否定之后即便再说「确认」也不应执行（挂起已取消）
        svc.chat.save_user(sid, "确认")
        list(svc.agent.chat(sid, "确认", agent_mode=True))
        assert any(getattr(f, "source_name", None) or f.name == "sample.md" for f in svc.db.list_files())

        # 不含确认关键词的无关回复也不会触发删除（如含「是」的普通句子）
        svc.chat.save_user(sid, "这个方案是可行的吗")
        list(svc.agent.chat(sid, "这个方案是可行的吗", agent_mode=True))
        assert any(getattr(f, "source_name", None) or f.name == "sample.md" for f in svc.db.list_files())
    finally:
        svc.db.close()


def test_agent_meta_persisted(tmp_path):
    cfg = _make_cfg(tmp_path)
    cfg.ensure_dirs()
    svc = Services(cfg)
    try:
        _ingest(svc)
        sid = svc.chat.create("meta 测试")
        svc.chat.save_user(sid, "什么是混合检索")
        list(svc.agent.chat(sid, "什么是混合检索", agent_mode=True))
        msgs = svc.chat.get_history(sid)
        asst = [m for m in msgs if m["role"] == "assistant"][-1]
        assert asst["meta"].get("used_tools") is True
        assert asst["meta"].get("tool_steps")
        assert asst["meta"].get("clarify") is False
    finally:
        svc.db.close()
