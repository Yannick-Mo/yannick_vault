"""splitter 切分测试（父子块 / 尺寸预算）。"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from core.loader import load_document
from core.splitter import split_blocks, estimate_tokens

FIXTURES = Path(__file__).resolve().parent.parent / "fixtures"


def test_estimate_tokens():
    assert estimate_tokens("hello world") == 2
    assert estimate_tokens("你好世界") == 4


def test_split_produces_parent_and_leaves():
    blocks = load_document(FIXTURES / "sample.md", Config())
    chunks = split_blocks(blocks, chunk_size=200, overlap=20, min_chunk_size=10)
    leaves = [c for c in chunks if c.parent_id is not None]
    parents = [c for c in chunks if c.parent_id is None]
    assert leaves, "应有叶子块"
    assert parents, "应有父块"
    # 每个叶子都有父块
    assert all(c.parent_id in {p.id for p in parents} for c in leaves)
    # 父块应包含叶子内容（章节范围更大或含标题）
    parent_by_id = {p.id: p for p in parents}
    for leaf in leaves:
        parent = parent_by_id[leaf.parent_id]
        assert parent.text  # 非空
    # 叶子不超 chunk 预算太多
    for leaf in leaves:
        assert estimate_tokens(leaf.text) <= 200 * 3  # 允许 overlap 缓冲


def Config():
    from config import Config as C

    return C()


def test_split_single_txt():
    blocks = load_document(FIXTURES / "sample.txt", Config())
    chunks = split_blocks(blocks, chunk_size=50, overlap=10, min_chunk_size=5)
    assert len(chunks) >= 2  # 父 + 叶子


def test_oversized_paragraph_hard_split():
    """超长段落（表格/代码块/长文）应按行硬切，叶子不超预算。"""
    from core.loader import ContentBlock

    big = "\n".join(f"这是第{i}行的内容，用于制造超长段落。" for i in range(300))
    blocks = [ContentBlock(text=big)]
    chunks = split_blocks(blocks, chunk_size=100, overlap=0, min_chunk_size=10)
    leaves = [c for c in chunks if c.parent_id is not None]
    assert len(leaves) >= 3, "超长段落应被切成多块"
    for leaf in leaves:
        assert estimate_tokens(leaf.text) <= 100 * 3, f"叶子超预算: {estimate_tokens(leaf.text)}"
    # 父块也受 token 预算约束（默认 2000）
    parents = [c for c in chunks if c.parent_id is None]
    for p in parents:
        assert estimate_tokens(p.text) <= 2000 * 2, f"父块超预算: {estimate_tokens(p.text)}"
