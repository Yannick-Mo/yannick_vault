"""工具注册表与权限分级测试。"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import numpy as np

from config import Config
from core import db as db_mod
from core.logging_setup import setup_logging
from core.services import Services
from core.tools import ToolContext, build_registry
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


class _FakeLLM:
    name = "fake_llm"

    def complete(self, prompt, history=None, stream=True, **kwargs):
        return "（假摘要）"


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
    cfg.ingest.update({"workers": 1})
    cfg.ensure_dirs()
    setup_logging(cfg.logs_dir)
    return Services(cfg)


def _ctx(svc, **kw) -> ToolContext:
    return ToolContext(
        cfg=svc.cfg, db=svc.db, retriever=svc.retriever, llm=_FakeLLM(),
        indexer=svc.indexer, ingest=svc.ingest, **kw,
    )


def _tmp() -> Path:
    return Path(__import__("tempfile").mkdtemp())


def test_registry_schema_covers_all_tools():
    svc = _services(_tmp())
    try:
        reg = build_registry(_ctx(svc))
        names = set(reg.names())
        assert {"search_kb", "list_docs", "get_doc_summary", "compare_docs", "get_kb_stats",
                "calculate", "web_search", "create_note", "kb_admin", "get_now"} <= names
        schemas = reg.schemas()
        assert len(schemas) == len(names)
        for s in schemas:
            assert s["type"] == "function"
            assert "name" in s["function"] and "parameters" in s["function"]
        # 权限分级
        perms = {spec.name: spec.permission for spec in reg._tools.values()}
        assert perms["web_search"] == "web"
        assert perms["kb_admin"] == "write"
        assert perms["search_kb"] == "read"
        # 描述串包含工具名（供系统提示词）
        desc = reg.describe()
        assert "search_kb" in desc and "kb_admin" in desc
    finally:
        svc.db.close()


def test_calculate_via_registry():
    svc = _services(_tmp())
    try:
        reg = build_registry(_ctx(svc))
        r = reg.execute("calculate", {"expression": "(3+5)*2"})
        assert r.ok and r.content.endswith("= 16")
        r2 = reg.execute("calculate", {"expression": "1/0"})
        assert not r2.ok
    finally:
        svc.db.close()


def test_web_search_blocked_when_disabled():
    svc = _services(_tmp())
    try:
        reg = build_registry(_ctx(svc, web_search_enabled=False))
        r = reg.execute("web_search", {"query": "python"})
        assert not r.ok and "未开启" in r.content
    finally:
        svc.db.close()


def test_unknown_tool():
    svc = _services(_tmp())
    try:
        reg = build_registry(_ctx(svc))
        r = reg.execute("nope", {})
        assert not r.ok and "未知工具" in r.content
    finally:
        svc.db.close()


def test_kb_admin_requires_confirmation_before_delete(tmp_path):
    svc = _services(tmp_path)
    try:
        raw = svc.cfg.raw_dir / "doc.md"
        raw.write_text("混合检索 内容", encoding="utf-8")
        assert svc.ingest.process_file(raw)["status"] == "indexed"
        fid = svc.db.list_files(limit=1)[0].id

        reg = build_registry(_ctx(svc, confirmed=False))
        r = reg.execute("kb_admin", {"action": "delete", "file_name": "doc.md"})
        assert not r.ok and r.needs_confirmation
        assert svc.db.get_file(fid) is not None  # 未确认不删除

        reg2 = build_registry(_ctx(svc, confirmed=True))
        r2 = reg2.execute("kb_admin", {"action": "delete", "file_name": "doc.md"})
        assert r2.ok and "已删除" in r2.content
        assert svc.db.get_file(fid) is None
    finally:
        svc.db.close()


def test_list_docs_and_get_kb_stats(tmp_path):
    svc = _services(tmp_path)
    try:
        (svc.cfg.raw_dir / "a.md").write_text("甲 内容", encoding="utf-8")
        (svc.cfg.raw_dir / "b.md").write_text("乙 内容", encoding="utf-8")
        svc.ingest.ingest_paths(list(svc.cfg.raw_dir.glob("*.md")))

        reg = build_registry(_ctx(svc))
        r = reg.execute("list_docs", {"ext": "md"})
        assert r.ok and "a.md" in r.content and "b.md" in r.content

        r2 = reg.execute("list_docs", {"keyword": "b"})
        assert r2.ok and "b.md" in r2.content and "a.md" not in r2.content

        st = reg.execute("get_kb_stats", {})
        assert st.ok and "向量块" in st.content
    finally:
        svc.db.close()
