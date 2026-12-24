"""知识库工具：search_kb / list_docs / get_doc_summary / compare_docs / get_kb_stats。"""
from __future__ import annotations

from datetime import datetime
from pathlib import Path

from core.logging_setup import get_logger
from core.tools.base import ToolResult, ToolSpec, arg, arg_int

log = get_logger("kb_tools")


# ---------------- 文档解析辅助 ----------------

def _resolve_doc(ctx, doc_id, file_name):
    """按 ID 或文件名定位文档。

    匹配优先级：全名（含扩展名）→ 去扩展名的文件名 → 子串。
    低优先级命中**多于一个**时返回 None（歧义），避免"报告"这种模糊名字
    在删除操作里命中到错误文档——宁可让上层追问，也不能删错。
    """
    if doc_id:
        try:
            return ctx.db.get_file(int(doc_id))
        except (TypeError, ValueError):
            return None
    if file_name:
        n = str(file_name).strip().lower()
        if not n:
            return None
        files = ctx.db.list_files(limit=100000)

        def display(f) -> str:
            return (getattr(f, "source_name", None) or f.name or "") or ""

        exact = [f for f in files if n == display(f).lower()]
        if len(exact) == 1:
            return exact[0]
        stem = [f for f in files if n == Path(display(f)).stem.lower()]
        if len(stem) == 1:
            return stem[0]
        fuzzy = [f for f in files if len(n) >= 2 and n in display(f).lower()]
        if len(fuzzy) == 1:
            return fuzzy[0]
        if len(fuzzy) > 1:
            log.warning("doc_name_ambiguous", name=file_name,
                        candidates=[display(f) for f in fuzzy[:5]])
            return None
    return None


def _resolve_time_doc_ids(ctx, date_from, date_to) -> list[int] | None:
    if not date_from and not date_to:
        return None
    t0 = t1 = None
    try:
        if date_from:
            t0 = datetime.strptime(str(date_from), "%Y-%m-%d").timestamp()
        if date_to:
            t1 = datetime.strptime(str(date_to), "%Y-%m-%d").timestamp() + 86399
    except ValueError:
        return None
    ids = []
    for f in ctx.db.list_files(status="indexed", limit=100000):
        ts = f.created_at
        if t0 is not None and ts < t0:
            continue
        if t1 is not None and ts > t1:
            continue
        ids.append(f.id)
    return ids


# ---------------- search_kb ----------------

def _search_kb(ctx, args):
    query = str(arg(args, "query", "")).strip()
    if not query:
        return ToolResult(ok=False, content="缺少检索关键词 query。")
    # 模型可能给出过大的 top_k（撑爆上下文与成本），夹紧到合理区间
    top_k = max(1, min(arg_int(args, "top_k", 5), 20))
    filters: dict = dict(ctx.filters or {})  # 继承对话页的文件筛选
    if arg(args, "file_names"):
        filters["file_names"] = list(args["file_names"])
    if arg(args, "doc_ids"):
        filters["doc_ids"] = [int(x) for x in args["doc_ids"]]
    tids = _resolve_time_doc_ids(ctx, arg(args, "date_from"), arg(args, "date_to"))
    if tids is not None:
        if not tids:
            return ToolResult(ok=False, content="指定时间范围内没有已索引的文档。")
        if "doc_ids" in filters:
            filters["doc_ids"] = [d for d in filters["doc_ids"] if d in tids]
        else:
            filters["doc_ids"] = tids

    try:
        hits = ctx.retriever.hybrid_search(query, top_k=top_k, filters=filters or None)
    except Exception as e:
        return ToolResult(ok=False, content=f"检索失败: {e}")
    if not hits:
        return ToolResult(ok=False, content=f"知识库中未找到与『{query}』相关的文档。")

    # 用全局引用登记表编号：与最终展示的 citations 一致，
    # 否则多次检索时模型写的 [2] 会被渲染成另一个文档
    numbered = ctx.citations.add(hits)
    per_hit = int(ctx.cfg.chat.get("max_reference_chars", 2000))
    lines, citations = [], []
    for i, h in numbered:
        text = (h.parent.text if h.parent else h.leaf.text)
        text = text[:per_hit]
        page = f"第{h.page}页" if h.page else "无页码"
        lines.append(f"[{i}] 《{h.file_name}》{page}（置信度 {h.cosine:.2f}）\n{text}")
        citations.append(
            {
                "id": i,
                "file_name": h.file_name,
                "page": h.page,
                "chunk_index": h.chunk_index,
                "text": text[:300],
                "similarity": round(h.cosine, 4),
                "chunk_id": h.chunk_id,
                "doc_id": h.doc_id,
            }
        )
    return ToolResult(
        ok=True,
        content="知识库检索结果：\n\n" + "\n\n".join(lines),
        data={"hits": hits},
        citations=citations,
    )


search_kb_spec = ToolSpec(
    name="search_kb",
    description=(
        "在知识库中检索相关内容，返回命中块（含文档名/页码/置信度）。"
        "回答知识库问题前优先调用；复杂问题应拆成多个子查询多次调用后综合回答。"
    ),
    parameters={
        "type": "object",
        "properties": {
            "query": {"type": "string", "description": "检索关键词/子问题"},
            "file_names": {"type": "array", "items": {"type": "string"}, "description": "限定文件名（可多个）"},
            "doc_ids": {"type": "array", "items": {"type": "integer"}, "description": "限定文档 ID"},
            "top_k": {"type": "integer", "description": "返回条数，默认 5"},
            "date_from": {"type": "string", "description": "起始日期 YYYY-MM-DD（按导入时间）"},
            "date_to": {"type": "string", "description": "结束日期 YYYY-MM-DD"},
        },
        "required": ["query"],
    },
    handler=_search_kb,
    permission="read",
)


# ---------------- list_docs ----------------

def _list_docs(ctx, args):
    status = str(arg(args, "status", "indexed"))
    ext = arg(args, "ext")
    keyword = arg(args, "keyword")
    limit = arg_int(args, "limit", 50)
    files = ctx.db.list_files(status=status, limit=100000)
    if ext:
        e = ext.lower().lstrip(".")
        files = [f for f in files if f.ext.lower().lstrip(".") == e]
    if keyword:
        kw = str(keyword).lower()
        files = [
            f for f in files
            if kw in (f.name or "").lower() or kw in (getattr(f, "source_name", None) or "").lower()
        ]
    files = files[:limit]
    if not files:
        return ToolResult(ok=True, content="没有匹配的文档。")
    lines = [
        f"{i}. 《{getattr(f, 'source_name', None) or f.name}》 (#{f.id}) · {f.ext} · {ctx.db.count_doc_chunks(f.id)} 块"
        for i, f in enumerate(files, 1)
    ]
    data = {
        "files": [
            {"id": f.id, "name": getattr(f, "source_name", None) or f.name, "ext": f.ext}
            for f in files
        ]
    }
    return ToolResult(ok=True, content=f"共 {len(files)} 个文档：\n" + "\n".join(lines), data=data)


list_docs_spec = ToolSpec(
    name="list_docs",
    description="列出知识库文档（支持按扩展名/关键词/状态筛选）。确认某个文档是否存在、拿到文档 ID 时使用。",
    parameters={
        "type": "object",
        "properties": {
            "ext": {"type": "string", "description": "扩展名，如 pdf / md"},
            "keyword": {"type": "string", "description": "文件名关键词"},
            "status": {"type": "string", "enum": ["indexed", "pending", "failed", "duplicate", "embedding_failed"]},
            "limit": {"type": "integer", "description": "最多返回条数，默认 50"},
        },
    },
    handler=_list_docs,
    permission="read",
)


# ---------------- get_doc_summary ----------------

def _get_doc_summary(ctx, args):
    doc = _resolve_doc(ctx, arg(args, "doc_id"), arg(args, "file_name"))
    if doc is None:
        return ToolResult(ok=False, content="未找到该文档，请先用 list_docs 确认文件名或 ID。")
    chunks = ctx.db.get_doc_chunks(doc.id)
    if not chunks:
        return ToolResult(ok=False, content=f"《{doc.name}》没有可摘要的内容块。")
    max_chars = arg_int(args, "max_chars", 8000)
    body = "\n\n".join(c.text for c in chunks)[:max_chars]
    title = getattr(doc, "source_name", None) or doc.name
    prompt = (
        f"请为以下文档生成结构化摘要：先用一句话概述，再列要点（含关键数字、结论、章节），最后给出核心结论。\n\n"
        f"【文档】{title}（共 {len(chunks)} 个内容块）\n\n【内容】\n{body}\n\n【摘要】"
    )
    try:
        out = ctx.llm.complete(prompt, stream=False)
        if not isinstance(out, str):
            out = "".join(out)
    except Exception as e:
        return ToolResult(ok=False, content=f"摘要生成失败：{e}")
    return ToolResult(ok=True, content=f"《{title}》摘要：\n\n{out}", data={"doc_id": doc.id})


get_doc_summary_spec = ToolSpec(
    name="get_doc_summary",
    description="获取单个文档的整体结构化摘要。用户问『XX文档讲了什么』『总结一下XX』时使用。",
    parameters={
        "type": "object",
        "properties": {
            "doc_id": {"type": "integer", "description": "文档 ID"},
            "file_name": {"type": "string", "description": "文件名（与 doc_id 二选一）"},
            "max_chars": {"type": "integer", "description": "送入摘要的正文预算，默认 8000"},
        },
    },
    handler=_get_doc_summary,
    permission="read",
)


# ---------------- compare_docs ----------------

def _sample_doc(ctx, doc, budget=6000) -> str:
    chunks = ctx.db.get_doc_chunks(doc.id)
    return "\n\n".join(c.text for c in chunks)[:budget]


def _compare_docs(ctx, args):
    a, b = arg(args, "doc_a"), arg(args, "doc_b")
    if not a or not b:
        return ToolResult(ok=False, content="需要 doc_a 和 doc_b 两个参数。")
    fa, fb = _resolve_doc(ctx, None, a), _resolve_doc(ctx, None, b)
    if fa is None:
        return ToolResult(ok=False, content=f"未找到文档《{a}》。")
    if fb is None:
        return ToolResult(ok=False, content=f"未找到文档《{b}》。")
    name_a = getattr(fa, "source_name", None) or fa.name
    name_b = getattr(fb, "source_name", None) or fb.name
    prompt = (
        f"对比以下两份文档，输出结构化对比：先列『共识』要点，再列『分歧』要点（每点标注出自《{name_a}》还是《{name_b}》），"
        f"最后给『一句话结论』。用 Markdown 表格或列表。\n\n"
        f"【文档A】《{name_a}》\n{_sample_doc(ctx, fa)}\n\n"
        f"【文档B】《{name_b}》\n{_sample_doc(ctx, fb)}"
    )
    try:
        out = ctx.llm.complete(prompt, stream=False)
        if not isinstance(out, str):
            out = "".join(out)
    except Exception as e:
        return ToolResult(ok=False, content=f"对比生成失败：{e}")
    return ToolResult(ok=True, content=f"《{name_a}》 vs 《{name_b}》\n\n{out}", data={"doc_a": fa.id, "doc_b": fb.id})


compare_docs_spec = ToolSpec(
    name="compare_docs",
    description="对比两份文档，输出共识/分歧/结论。用户要求『对比/区别/差异』两份文档时使用。",
    parameters={
        "type": "object",
        "properties": {
            "doc_a": {"type": "string", "description": "文档A文件名"},
            "doc_b": {"type": "string", "description": "文档B文件名"},
        },
        "required": ["doc_a", "doc_b"],
    },
    handler=_compare_docs,
    permission="read",
)


# ---------------- get_kb_stats ----------------

def _get_kb_stats(ctx, args):
    st = ctx.db.stats()
    lines = [
        f"- 文档总数：{sum(st['files'].values())}",
        f"- 已索引：{st['files'].get('indexed', 0)}",
        f"- 向量块：{st['chunks']}",
        f"- 失败/待重试：{st['files'].get('failed', 0) + st['files'].get('embedding_failed', 0)}",
        f"- 重复：{st['files'].get('duplicate', 0)}",
    ]
    return ToolResult(ok=True, content="知识库统计：\n" + "\n".join(lines), data=st)


get_kb_stats_spec = ToolSpec(
    name="get_kb_stats",
    description="查看知识库统计信息（文档数/向量块数/失败数）。",
    parameters={"type": "object", "properties": {}},
    handler=_get_kb_stats,
    permission="read",
)
