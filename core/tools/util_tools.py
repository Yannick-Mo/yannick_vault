"""通用工具：calculate / web_search / create_note / kb_admin / get_now。"""
from __future__ import annotations

import ast
import math
import time

from core.tools.base import ToolResult, ToolSpec, arg, arg_int
from core.tools.kb_tools import _get_kb_stats, _resolve_doc


# ---------------- 安全计算 ----------------

_MATH_FUNCS = {
    "abs": abs,
    "round": round,
    "min": min,
    "max": max,
    "sqrt": math.sqrt,
    "pow": math.pow,
    "log": math.log,
    "log10": math.log10,
    "exp": math.exp,
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "floor": math.floor,
    "ceil": math.ceil,
    "pi": math.pi,
    "e": math.e,
}

_OPS = {
    ast.Add: lambda a, b: a + b,
    ast.Sub: lambda a, b: a - b,
    ast.Mult: lambda a, b: a * b,
    ast.Div: lambda a, b: a / b,
    ast.FloorDiv: lambda a, b: a // b,
    ast.Mod: lambda a, b: a % b,
    ast.Pow: lambda a, b: a ** b,
}


def _guard_pow(base, exp) -> None:
    """拦掉 `9**9**9` 这类会把进程算死的表达式。

    表达式由 LLM 生成（而文档内容可以影响 LLM），所以必须有规模上限，
    否则一次恶意/失误输入就能占满 CPU 与内存。
    """
    if isinstance(exp, int) and isinstance(base, int):
        if abs(base) > 1 and exp > 1000:
            raise ValueError("指数过大，已拒绝计算。")
        if exp > 10000:
            raise ValueError("指数过大，已拒绝计算。")


def safe_eval(expression: str):
    """AST 白名单求值：仅允许数字、四则运算、幂、常用 math 函数。"""
    expr = expression.strip().replace("×", "*").replace("÷", "/").replace("^", "**")
    if not expr:
        raise ValueError("表达式为空。")
    try:
        tree = ast.parse(expr, mode="eval")
    except (SyntaxError, ValueError):
        raise ValueError("表达式语法不受支持。")

    def _eval(node):
        if isinstance(node, ast.Expression):
            return _eval(node.body)
        if isinstance(node, ast.Constant):
            if isinstance(node.value, (int, float)):
                return node.value
            raise ValueError("仅支持数字计算。")
        if isinstance(node, ast.BinOp):
            op = _OPS.get(type(node.op))
            if op is None:
                raise ValueError(f"不支持的操作符 {type(node.op).__name__}。")
            left, right = _eval(node.left), _eval(node.right)
            if isinstance(node.op, ast.Pow):
                _guard_pow(left, right)
            try:
                return op(left, right)
            except OverflowError:
                raise ValueError("计算结果溢出（数值过大）。") from None
        if isinstance(node, ast.UnaryOp):
            if isinstance(node.op, ast.USub):
                return -_eval(node.operand)
            if isinstance(node.op, ast.UAdd):
                return +_eval(node.operand)
            raise ValueError("不支持的一元操作。")
        if isinstance(node, ast.Name):
            if node.id in _MATH_FUNCS and callable(_MATH_FUNCS[node.id]):
                return _MATH_FUNCS[node.id]
            raise ValueError("不允许的符号。")
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in _MATH_FUNCS:
                fn = _MATH_FUNCS[node.func.id]
                if not callable(fn):
                    raise ValueError("不允许的符号。")
                try:
                    return fn(*[_eval(a) for a in node.args])
                except OverflowError:
                    raise ValueError("计算结果溢出（数值过大）。") from None
            raise ValueError("仅支持 math 函数调用。")
        raise ValueError("不支持的表达式语法。")

    try:
        val = _eval(tree)
    except ZeroDivisionError:
        raise ValueError("除数为 0，无法计算。")
    except RecursionError:
        raise ValueError("表达式嵌套过深，无法计算。")
    if isinstance(val, float):
        val = round(val, 10)
    return val


def _calculate(ctx, args):
    expr = str(arg(args, "expression", "")).strip()
    if not expr:
        return ToolResult(ok=False, content="缺少表达式 expression。")
    try:
        val = safe_eval(expr)
        return ToolResult(ok=True, content=f"{expr} = {val}", data={"value": val})
    except ValueError as e:
        return ToolResult(ok=False, content=f"计算失败：{e}")


calculate_spec = ToolSpec(
    name="calculate",
    description="执行数学计算（四则运算、幂、取模、常用 math 函数如 sqrt/log/sin）。",
    parameters={
        "type": "object",
        "properties": {"expression": {"type": "string", "description": "如 (3+5)*2 或 sqrt(144) 或 2**10"}},
        "required": ["expression"],
    },
    handler=_calculate,
    permission="read",
)


# ---------------- web_search ----------------

def _web_search(ctx, args):
    query = str(arg(args, "query", "")).strip()
    if not query:
        return ToolResult(ok=False, content="缺少检索词 query。")
    try:
        from duckduckgo_search import DDGS
    except ImportError as e:  # pragma: no cover
        return ToolResult(ok=False, content=f"联网搜索库未安装：{e}")
    try:
        with DDGS() as ddgs:
            results = list(ddgs.text(query, max_results=arg_int(args, "max_results", 5)))
    except Exception as e:
        return ToolResult(ok=False, content=f"联网搜索失败：{e}")
    if not results:
        return ToolResult(ok=False, content="联网未搜到结果。")
    lines = [
        f"[{i}] {r.get('title', '')}\n{r.get('body', '')}\n来源: {r.get('href', '')}"
        for i, r in enumerate(results, 1)
    ]
    return ToolResult(
        ok=True,
        content="【联网结果】（非知识库内容）\n\n" + "\n\n".join(lines),
        data={"results": results},
    )


web_search_spec = ToolSpec(
    name="web_search",
    description="通过 DuckDuckGo 联网搜索实时信息。知识库查不到、或需要最新资讯时使用（需联网开关开启）。",
    parameters={
        "type": "object",
        "properties": {
            "query": {"type": "string", "description": "搜索关键词"},
            "max_results": {"type": "integer", "description": "返回条数，默认 5"},
        },
        "required": ["query"],
    },
    handler=_web_search,
    permission="web",
)


# ---------------- create_note ----------------

def _create_note(ctx, args):
    title = str(arg(args, "title", "")).strip() or f"note-{int(time.time())}"
    content = str(arg(args, "content", "")).strip()
    if not content:
        return ToolResult(ok=False, content="笔记内容为空。")
    notes = ctx.cfg.notes_dir
    notes.mkdir(parents=True, exist_ok=True)
    safe = "".join(c for c in title if c.isalnum() or c in "-_ .") or "note"
    path = notes / f"{safe}.md"
    ts = time.strftime("%Y-%m-%d %H:%M")
    path.write_text(f"# {title}\n\n> 由 YannickVault Agent 生成于 {ts}\n\n{content}\n", encoding="utf-8")
    return ToolResult(
        ok=True,
        content=f"已生成笔记：`{path}`（{len(content)} 字）",
        data={"path": str(path)},
    )


create_note_spec = ToolSpec(
    name="create_note",
    description="把总结/要点/周报等内容保存为 Markdown 笔记文件，返回文件路径。用户要求『输出文档/生成周报/存成笔记』时使用。",
    parameters={
        "type": "object",
        "properties": {
            "title": {"type": "string", "description": "笔记标题/文件名"},
            "content": {"type": "string", "description": "Markdown 正文"},
        },
        "required": ["title", "content"],
    },
    handler=_create_note,
    permission="write",
)


# ---------------- kb_admin ----------------

def _kb_admin(ctx, args):
    action = str(arg(args, "action", "")).strip().lower()
    if action == "stats":
        return _get_kb_stats(ctx, args)
    if action == "delete":
        doc = _resolve_doc(ctx, arg(args, "doc_id"), arg(args, "file_name"))
        if doc is None:
            return ToolResult(ok=False, content="未找到要删除的文档，请先用 list_docs 确认文件名或 ID。")
        name = getattr(doc, "source_name", None) or doc.name
        n = ctx.db.count_doc_chunks(doc.id)
        if not ctx.confirmed:
            return ToolResult(
                ok=False,
                needs_confirmation=True,
                content=(
                    f"【需确认】将删除文档《{name}》(#{doc.id}) 及其 {n} 个向量块，"
                    "该操作不可撤销。请向用户明确说明删除对象，征求『确认』后再执行。"
                ),
                data={"action": "delete", "doc_id": doc.id, "file_name": name},
            )
        ctx.ingest.delete_file(doc.id)
        return ToolResult(ok=True, content=f"已删除文档《{name}》(#{doc.id})。")
    return ToolResult(ok=False, content=f"不支持的管理操作：{action}（支持 delete / stats）。")


kb_admin_spec = ToolSpec(
    name="kb_admin",
    description="管理知识库。action=delete 删除指定文档（破坏性操作，必须先与用户确认）；action=stats 查看统计。",
    parameters={
        "type": "object",
        "properties": {
            "action": {"type": "string", "enum": ["delete", "stats"], "description": "操作类型"},
            "doc_id": {"type": "integer", "description": "文档 ID"},
            "file_name": {"type": "string", "description": "文件名（与 doc_id 二选一）"},
        },
        "required": ["action"],
    },
    handler=_kb_admin,
    permission="write",
)


# ---------------- get_now ----------------

def _get_now(ctx, args):
    return ToolResult(
        ok=True,
        content=f"当前时间：{time.strftime('%Y-%m-%d %H:%M:%S')}",
        data={"now": time.strftime("%Y-%m-%d %H:%M:%S")},
    )


get_now_spec = ToolSpec(
    name="get_now",
    description="获取当前日期与时间（判断今天/上周/最近等时间表达时使用）。",
    parameters={"type": "object", "properties": {}},
    handler=_get_now,
    permission="read",
)
