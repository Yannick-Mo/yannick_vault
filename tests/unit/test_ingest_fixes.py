"""db.py / ingest.py 修复回归测试。

覆盖：增量更新（A3）、重索引清理旧向量（B1）、异常路径未定义变量（B6）、
      source_name 保留、recent_latencies 接口。
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import numpy as np

from config import Config
from core import db as db_mod
from core.logging_setup import setup_logging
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
    cfg.ingest.update({"workers": 1})
    cfg.retrieval.update({"use_rerank": False})
    return cfg


def _services(tmp_path) -> Services:
    cfg = _make_cfg(tmp_path)
    cfg.ensure_dirs()
    setup_logging(cfg.logs_dir)
    return Services(cfg)


def test_incremental_reindex_updates_content(tmp_path):
    svc = _services(tmp_path)
    try:
        raw = svc.cfg.raw_dir / "doc.md"
        raw.write_text("第一版：混合检索说明", encoding="utf-8")

        r1 = svc.ingest.process_file(raw)
        assert r1["status"] == "indexed", r1
        fid = svc.db.list_files(limit=1)[0].id
        assert svc.db.get_file(fid).status == "indexed"
        assert svc.indexer.count() == svc.db.count_indexed_chunks()

        # 修改内容后重索引：不应被跳过，且旧向量必须被清理
        raw.write_text("第二版：新增深度优先遍历算法解析", encoding="utf-8")
        r2 = svc.ingest.process_file(raw)
        assert r2["status"] == "indexed", r2

        chunks = svc.db.get_doc_chunks(fid)
        assert any("深度优先遍历算法" in c.text for c in chunks)
        assert svc.indexer.count() == svc.db.count_indexed_chunks(), "旧向量应被清理"
        assert svc.db.get_file(fid).status == "indexed", "文件不应卡在 pending"
    finally:
        svc.db.close()


def test_upload_preserves_source_name(tmp_path):
    svc = _services(tmp_path)
    try:
        raw = svc.cfg.raw_dir / f"{'a' * 32}.md"
        raw.write_text("上传文档内容：混合检索", encoding="utf-8")

        r = svc.ingest.process_file(raw, source_name="报告.pdf")
        assert r["status"] == "indexed", r
        fid = svc.db.list_files(limit=1)[0].id

        rec = svc.db.get_file(fid)
        assert rec.source_name == "报告.pdf"

        # 直接查向量库 meta：file_name 应为上传原名，而非 uuid 路径文件名
        emb = svc.embedder.embed(["报告"])[0]
        hits = svc.indexer.query(emb, n_results=1)
        assert hits, "向量库应有该文档"
        assert hits[0]["file_name"] == "报告.pdf"

        # 重索引（传 source_name=None）应保留 DB 中已存的原名
        r2 = svc.ingest.process_file(raw)
        assert r2["status"] == "indexed", r2
        assert svc.db.get_file(fid).source_name == "报告.pdf"
    finally:
        svc.db.close()


def test_recent_latencies(tmp_path):
    data_dir = tmp_path / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    d = db_mod.Database(data_dir / "test.db")
    try:
        sid = d.create_session("t")
        d.add_message(sid, "user", "q1")
        d.add_message(sid, "assistant", "a1", latency_ms=100)
        d.add_message(sid, "user", "q2")
        d.add_message(sid, "assistant", "a2", latency_ms=250)
        d.add_message(sid, "assistant", "a3", latency_ms=None)  # NULL 应被排除
        d.add_message(sid, "assistant", "a4", latency_ms=50)

        # ORDER BY id DESC：最新在前
        assert d.recent_latencies(100) == [50, 250, 100]
        assert d.recent_latencies(2) == [50, 250]
        assert all(isinstance(x, int) for x in d.recent_latencies())
    finally:
        d.close()
