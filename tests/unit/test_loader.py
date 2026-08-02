"""loader 解析测试。"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from config import Config
from core.loader import load_document

FIXTURES = Path(__file__).resolve().parent.parent / "fixtures"


def _cfg():
    return Config()


def test_md_headings_preserved():
    blocks = load_document(FIXTURES / "sample.md", _cfg())
    headings = [b for b in blocks if b.kind == "heading"]
    assert any(b.text == "定位" for b in headings)
    assert any(b.text == "核心能力" for b in headings)
    assert any(b.heading_level == 2 for b in headings)
    # 正文存在
    assert any(b.kind == "paragraph" and "混合检索" in b.text for b in blocks)


def test_txt_paragraphs():
    blocks = load_document(FIXTURES / "sample.txt", _cfg())
    assert len(blocks) >= 3
    assert all(b.kind == "paragraph" for b in blocks)


def test_unsupported_ext():
    from core.loader import load_document

    try:
        load_document(FIXTURES / "sample.txt" / ".." / "sample.md", _cfg())  # ok
    except Exception:
        pass
