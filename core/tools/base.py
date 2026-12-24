"""工具层基础：ToolSpec / ToolResult / ToolContext / ToolRegistry。

权限分级：
- read     只读（检索/列举/统计），无副作用
- web      联网（发送问题文本到外部服务），需显式开关
- write    写操作（创建笔记/删除文档），删除需用户确认
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Callable

if TYPE_CHECKING:  # pragma: no cover
    from config import Config
    from core.db import Database
    from core.indexer import Indexer
    from core.ingest import IngestEngine
    from core.retriever import Retriever


@dataclass
class ToolResult:
    ok: bool
    content: str
    data: dict = field(default_factory=dict)
    citations: list = field(default_factory=list)
    needs_confirmation: bool = False
    suggestion: str = ""


class CitationRegistry:
    """一次 Agent 运行内的全局引用登记表。

    解决的问题：search_kb 每次调用都从 [1] 重新编号，而最终展示的 citations 是
    全局累计编号。Agent 多次检索时两者必然错位，模型写的 [2] 会指向另一个文档
    （溯源失真）。这里让"模型看到的编号"与"最终展示的编号"来自同一张表，
    并且同一块重复命中不会占两个编号。
    """

    def __init__(self) -> None:
        self._id_by_key: dict[str, int] = {}
        self._hit_by_key: dict[str, object] = {}

    @staticmethod
    def _key(hit) -> str:
        return f"{getattr(hit, 'doc_id', 0)}:{getattr(hit, 'chunk_id', 0)}"

    def add(self, hits) -> list[tuple[int, object]]:
        """登记命中，返回 [(全局编号, hit)]（重复命中返回既有编号）。"""
        out: list[tuple[int, object]] = []
        for h in hits or []:
            key = self._key(h)
            cid = self._id_by_key.get(key)
            if cid is None:
                cid = len(self._id_by_key) + 1
                self._id_by_key[key] = cid
                self._hit_by_key[key] = h
            out.append((cid, self._hit_by_key[key]))
        return out

    def ordered(self, limit: int | None = None) -> list:
        """按编号顺序返回去重后的命中（供最终 citations / grounding 使用）。"""
        items = sorted(self._id_by_key.items(), key=lambda kv: kv[1])
        hits = [self._hit_by_key[k] for k, _ in items]
        return hits[:limit] if limit else hits

    def __len__(self) -> int:
        return len(self._id_by_key)


@dataclass
class ToolContext:
    """工具执行上下文：注入全部服务依赖。"""

    cfg: "Config"
    db: "Database"
    retriever: "Retriever"
    llm: object
    indexer: "Indexer"
    ingest: "IngestEngine"
    web_search_enabled: bool = False
    confirmed: bool = False
    filters: dict | None = None  # 来自对话页的文件筛选（file_names/doc_ids）
    citations: CitationRegistry = field(default_factory=CitationRegistry)


@dataclass
class ToolSpec:
    name: str
    description: str
    parameters: dict  # JSON Schema: {"type":"object","properties":...,"required":[...]}
    handler: Callable[[ToolContext, dict], ToolResult]
    permission: str = "read"  # read | web | write
    needs_confirm: bool = False


class ToolRegistry:
    """按名字注册/执行工具，并提供 OpenAI function schema。"""

    def __init__(self, ctx: ToolContext) -> None:
        self.ctx = ctx
        self._tools: dict[str, ToolSpec] = {}

    def register(self, spec: ToolSpec) -> None:
        self._tools[spec.name] = spec

    def register_all(self, *specs: ToolSpec) -> None:
        for s in specs:
            self.register(s)

    def get(self, name: str) -> ToolSpec | None:
        return self._tools.get(name)

    def names(self) -> list[str]:
        return list(self._tools)

    def schemas(self) -> list[dict]:
        """OpenAI function calling 格式的 schema 列表。"""
        out = []
        for spec in self._tools.values():
            out.append(
                {
                    "type": "function",
                    "function": {
                        "name": spec.name,
                        "description": spec.description,
                        "parameters": spec.parameters,
                    },
                }
            )
        return out

    def describe(self) -> str:
        """给系统提示词的纯文本工具清单。"""
        lines = []
        for spec in self._tools.values():
            params = ", ".join(
                p
                + (f"({', '.join(s.get('enum', []) or ['自由'])})" if False else "")
                for p in spec.parameters.get("properties", {})
            )
            req = spec.parameters.get("required", [])
            lines.append(f"- {spec.name}({params})：{spec.description}" + (f" [必填: {', '.join(req)}]" if req else ""))
        return "\n".join(lines)

    def execute(self, name: str, args: dict, ctx: ToolContext | None = None) -> ToolResult:
        ctx = ctx or self.ctx
        spec = self._tools.get(name)
        if spec is None:
            return ToolResult(ok=False, content=f"未知工具: {name}")
        if spec.permission == "web" and not ctx.web_search_enabled:
            return ToolResult(ok=False, content="联网搜索未开启（请到对话页/设置开启联网开关）。")
        if spec.needs_confirm and not ctx.confirmed:
            return ToolResult(
                ok=False,
                needs_confirmation=True,
                content="此操作需要用户确认后才能执行，请先向用户说明将要执行的操作并征求确认。",
            )
        try:
            args = args or {}
            return spec.handler(ctx, args)
        except Exception as e:
            return ToolResult(ok=False, content=f"工具 {name} 执行失败: {e}")


def arg(args: dict, key: str, default=None):
    v = args.get(key)
    return default if v in (None, "", []) else v


def arg_float(args: dict, key: str, default: float) -> float:
    try:
        return float(args.get(key, default))
    except (TypeError, ValueError):
        return default


def arg_int(args: dict, key: str, default: int) -> int:
    try:
        return int(args.get(key, default))
    except (TypeError, ValueError):
        return default


def json_args(args: dict) -> str:
    return json.dumps(args, ensure_ascii=False)
