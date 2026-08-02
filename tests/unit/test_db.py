"""SQLite SSOT 层测试。"""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from core import db as db_mod
from core.db import ST_INDEXED, Chunk


def _db(tmp: str) -> db_mod.Database:
    return db_mod.Database(Path(tmp) / "test.db")


def test_upsert_and_dedup(tmp_path):
    d = _db(str(tmp_path))
    rec, is_new = d.upsert_file("/a.md", "hash1", 100.0, ".md")
    assert is_new
    assert rec.status == "pending"
    rec2, is_new2 = d.upsert_file("/a.md", "hash1", 100.0, ".md")
    assert not is_new2  # 同 hash 同路径视为已存在（但不跳过，仅返回 False）
    d.close()


def test_replace_chunks_cascade():
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        d = db_mod.Database(Path(tmp) / "test.db")
        try:
            rec, _ = d.upsert_file("/a.md", "h", 1.0, ".md")
            chunks = [Chunk(id=0, doc_id=rec.id, parent_id=None, index=i, text=f"text{i}", token_len=5) for i in range(3)]
            ids1 = d.replace_chunks(rec.id, chunks)
            assert len(ids1) == 3
            # 重建 chunks（删除旧的）
            chunks2 = [Chunk(id=0, doc_id=rec.id, parent_id=None, index=0, text="new", token_len=5)]
            ids2 = d.replace_chunks(rec.id, chunks2)
            assert len(d.get_doc_chunks(rec.id)) == 1
            assert ids2 != ids1
        finally:
            d.close()


def test_sessions_and_messages(tmp_path):
    d = _db(str(tmp_path))
    sid = d.create_session("t")
    d.add_message(sid, "user", "你好")
    d.add_message(sid, "assistant", "你好呀", citations=[{"id": 1}])
    msgs = d.get_messages(sid)
    assert len(msgs) == 2
    assert msgs[1]["citations"][0]["id"] == 1
    d.delete_session(sid)
    assert d.get_messages(sid) == []
    d.close()


def test_find_indexed_by_hash(tmp_path):
    d = _db(str(tmp_path))
    rec, _ = d.upsert_file("/a.md", "abc", 1.0, ".md")
    d.mark_file_status(rec.id, ST_INDEXED)
    dup, _ = d.upsert_file("/b.md", "abc", 2.0, ".md")
    found = d.find_indexed_by_hash("abc", exclude_id=dup.id)
    assert found is not None and found.id == rec.id
    d.close()
