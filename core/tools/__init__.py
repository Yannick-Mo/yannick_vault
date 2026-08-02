"""工具层：注册全部工具，构建 ToolRegistry。"""
from __future__ import annotations

from core.tools.base import ToolContext, ToolRegistry, ToolResult, ToolSpec
from core.tools.kb_tools import (
    compare_docs_spec,
    get_doc_summary_spec,
    get_kb_stats_spec,
    list_docs_spec,
    search_kb_spec,
)
from core.tools.util_tools import (
    calculate_spec,
    create_note_spec,
    get_now_spec,
    kb_admin_spec,
    web_search_spec,
)


def build_registry(ctx: ToolContext) -> ToolRegistry:
    reg = ToolRegistry(ctx)
    reg.register_all(
        search_kb_spec,
        list_docs_spec,
        get_doc_summary_spec,
        compare_docs_spec,
        get_kb_stats_spec,
        calculate_spec,
        web_search_spec,
        create_note_spec,
        kb_admin_spec,
        get_now_spec,
    )
    return reg
