"""智能切分：Markdown/Word 标题层级 → 章节 → 段落 → 语义窗口。

产出父子块：
- 叶子块（leaf）：**唯一参与检索的单元**，粒度小，写入向量库与 BM25；
- 父块（parent）：所属章节的一段连续上下文，**只用于喂给 LLM**，不进检索索引。

父子归属用"段落序号"精确映射，不再用字符偏移估算。
页码（PDF 页 / PPTX 幻灯片）从 ContentBlock 一路带到叶子块。

注意：split_blocks 内部使用临时负 id 标记父子关系，
由 db.replace_chunks 在落库时映射为真实自增 id（父块先写）。
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from core.db import Chunk
from core.loader import ContentBlock
from core.logging_setup import get_logger

log = get_logger("splitter")


def estimate_tokens(text: str) -> int:
    """中文按字、英文按词粗略估计 token 数。"""
    cjk = sum(1 for ch in text if "\u4e00" <= ch <= "\u9fff" or "\u3040" <= ch <= "\u30ff")
    words = len(re.findall(r"[A-Za-z0-9_]+", text))
    return cjk + words


def _split_paragraphs(text: str) -> list[str]:
    return [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]


@dataclass
class _Section:
    title: str = ""
    paragraphs: list[str] = field(default_factory=list)
    pages: list[int | None] = field(default_factory=list)  # 与 paragraphs 一一对应

    def page_of(self, idx: int) -> int | None:
        return self.pages[idx] if 0 <= idx < len(self.pages) else None

    def append(self, paragraph: str, page: int | None) -> None:
        self.paragraphs.append(paragraph)
        self.pages.append(page)

    @property
    def text(self) -> str:
        return "\n\n".join(self.paragraphs)


def _build_sections(blocks: list[ContentBlock]) -> list[_Section]:
    """按标题层级把文档切成有序 section 列表。

    每个标题都开启一个新 section（这是"父块 = 所属章节上下文"的前提）；
    标题之前的正文归入一个无标题的前置 section。
    """
    sections: list[_Section] = []
    stack: list[tuple[int, str]] = []  # (level, heading_text)
    current: _Section | None = None

    def current_title() -> str:
        return " / ".join(t for _, t in stack)

    for b in blocks:
        if b.kind == "heading" and b.heading_level > 0:
            while stack and stack[-1][0] >= b.heading_level:
                stack.pop()
            stack.append((b.heading_level, b.text))
            current = _Section(title=current_title())
            sections.append(current)
            continue
        paragraphs = _split_paragraphs(b.text) if b.text and b.text.strip() else []
        if not paragraphs:
            continue
        if current is None:
            current = _Section(title=current_title())
            sections.append(current)
        for para in paragraphs:
            current.append(para, b.page)
    if not sections:
        # 纯标题文档：保留标题文本，避免整篇内容丢失却被标记为已索引
        sections = [_Section(title=current_title())]
    return sections


def split_blocks(
    blocks: list[ContentBlock],
    chunk_size: int = 800,
    overlap: int = 100,
    min_chunk_size: int = 60,
    max_parent_tokens: int = 2000,
) -> list[Chunk]:
    """返回 Chunk 列表。顺序：每个章节先父块、后叶子；父子用临时负 id 关联。"""
    chunk_size = max(chunk_size, 40)
    overlap = min(overlap, chunk_size // 2)
    sections = _build_sections(blocks)

    out: list[Chunk] = []
    id_counter = [0]  # 负 id 计数器（闭包可变）

    def new_id() -> int:
        id_counter[0] -= 1
        return id_counter[0]

    idx = 0
    for sec in sections:
        parent_chunks, parent_starts = _split_parent(sec, max_parent_tokens, new_id)
        leaves, leaf_starts, leaf_pages = _split_leaves(sec, chunk_size, overlap, min_chunk_size)

        out.extend(parent_chunks)
        for text, start, page in zip(leaves, leaf_starts, leaf_pages):
            parent_i = _locate_parent(start, parent_starts)
            parent = parent_chunks[parent_i] if parent_chunks else None
            out.append(
                Chunk(
                    id=new_id(),
                    doc_id=0,
                    parent_id=parent.id if parent else None,
                    index=idx,
                    text=text,
                    page=page,
                    token_len=estimate_tokens(text),
                )
            )
            idx += 1
        for p in parent_chunks:
            p.index = idx
            idx += 1
    return out


def _prefix_title(title: str, limit: int = 80) -> str:
    return title[:limit].strip() if title else ""


def _split_parent(
    sec: _Section, max_tokens: int, new_id
) -> tuple[list[Chunk], list[int]]:
    """父块：章节按段落切成 ≤max_tokens 的段，每段带标题前缀；超长段先硬切。

    返回 (父块列表, 每个父块的起始段落序号)。
    """
    chunks: list[Chunk] = []
    starts: list[int] = []
    title = _prefix_title(sec.title)
    buf: list[tuple[int, str]] = []  # (段落序号, 文本片段)
    cur_tokens = 0

    def flush() -> None:
        nonlocal cur_tokens, buf
        if not buf:
            return
        head = f"【{title}】\n" if title else ""
        text = head + "\n\n".join(t for _, t in buf)
        first_idx = buf[0][0]
        chunks.append(
            Chunk(
                id=new_id(),
                doc_id=0,
                parent_id=None,
                index=0,
                text=text,
                page=sec.page_of(first_idx),
                token_len=estimate_tokens(text),
            )
        )
        starts.append(first_idx)
        cur_tokens = 0
        buf = []

    for i, para in enumerate(sec.paragraphs):
        for piece in _hard_split_text(para, max_tokens):
            piece_tokens = estimate_tokens(piece)
            if cur_tokens + piece_tokens > max_tokens and buf:
                flush()
            buf.append((i, piece))
            cur_tokens += piece_tokens + 2
    flush()
    if not chunks:
        text = f"【{title}】" if title else "(空章节)"
        chunks.append(
            Chunk(id=new_id(), doc_id=0, parent_id=None, index=0, text=text,
                  page=sec.page_of(0), token_len=estimate_tokens(text))
        )
        starts.append(0)
    return chunks, starts


def _split_leaves(
    sec: _Section, chunk_size: int, overlap: int, min_chunk_size: int
) -> tuple[list[str], list[int], list[int | None]]:
    """叶子块：按 token 预算累积段落，带 overlap，过短合并。

    返回 (叶子文本列表, 每个叶子的起始段落序号, 每个叶子的页码)。
    """
    title = _prefix_title(sec.title)
    head = f"【{title}】\n" if title else ""
    leaves: list[str] = []
    starts: list[int] = []
    pages: list[int | None] = []

    cur_buf: list[tuple[int, str]] = []
    cur_tokens = 0

    def flush(force: bool = False) -> None:
        nonlocal cur_buf, cur_tokens
        if not cur_buf:
            return
        text = head + "\n\n".join(t for _, t in cur_buf)
        tokens = estimate_tokens(text)
        if not force and tokens < min_chunk_size and leaves:
            # 过短 → 并入上一块；starts/pages 保持上一块的值，避免索引错位
            leaves[-1] = leaves[-1] + "\n\n" + "\n\n".join(t for _, t in cur_buf)
            cur_buf = []
            cur_tokens = 0
            return
        first_idx = cur_buf[0][0]
        leaves.append(text)
        starts.append(first_idx)
        pages.append(sec.page_of(first_idx))
        keep = _tail_pieces(cur_buf, overlap)
        cur_buf = keep
        cur_tokens = estimate_tokens(head + "\n\n".join(t for _, t in keep)) if keep else 0

    def push(piece: str, para_idx: int) -> None:
        nonlocal cur_tokens
        piece_tokens = estimate_tokens(piece)
        if cur_tokens + piece_tokens > chunk_size and cur_buf:
            flush()
        cur_buf.append((para_idx, piece))
        cur_tokens += piece_tokens + 2

    for i, para in enumerate(sec.paragraphs):
        for piece in _hard_split_text(para, chunk_size):
            push(piece, i)
    if cur_buf:
        flush(force=True)
    if not leaves:
        leaves.append(f"【{title}】" if title else "(空章节)")
        starts.append(0)
        pages.append(sec.page_of(0))
    return leaves, starts, pages


def _hard_split_text(text: str, max_tokens: int) -> list[str]:
    """超长段落按行硬切分，保证单片不超过 max_tokens；超长单行按字符再切。"""
    if estimate_tokens(text) <= max_tokens:
        return [text]
    parts: list[str] = []
    for ln in text.split("\n"):
        if estimate_tokens(ln) > max_tokens:
            # 按 token 预算折算出字符步长（CJK 约 1 字 1 token，英文按 4 字符 1 token 估）
            step = max(int(max_tokens * 1.2), 200)
            for i in range(0, len(ln), step):
                parts.append(ln[i : i + step])
            continue
        if parts and estimate_tokens(parts[-1] + "\n" + ln) <= max_tokens:
            parts[-1] = f"{parts[-1]}\n{ln}"
        else:
            parts.append(ln)
    return [p for p in parts if p.strip()] or [text]


def _tail_pieces(buf: list[tuple[int, str]], overlap_tokens: int) -> list[tuple[int, str]]:
    """取末尾近似 overlap 的段落（保留其原始段落序号）。"""
    if overlap_tokens <= 0 or not buf:
        return []
    acc, keep = 0, []
    for item in reversed(buf):
        acc += estimate_tokens(item[1])
        keep.append(item)
        if acc >= overlap_tokens:
            break
    return list(reversed(keep))


def _locate_parent(start: int, parent_starts: list[int]) -> int:
    """按起始段落序号找叶子所属父块下标（精确映射，边界归入后一个父块之前的父块）。"""
    if not parent_starts:
        return 0
    best = 0
    for i, s in enumerate(parent_starts):
        if s <= start:
            best = i
        else:
            break
    return best
