"""Agent 编排：Agent 模式（ReAct 工具循环）与经典 RAG 模式统一入口。

- 默认 Agent 模式：意图分流 + 多轮工具调用 + 双保险拒答护栏 + 管理操作确认。
- LLM 不支持工具时自动降级为经典 RAG（qa_engine），保持向后兼容。
- 事件流：(kind, data)。kind ∈ {tool, tool_result, delta, result}。
"""
from __future__ import annotations

import time
from typing import Iterator

from core import db as db_mod
from core.agent_loop import AgentLoop
from core.chat import ChatManager
from core.logging_setup import get_logger, set_trace_id
from core.qa_engine import AnswerResult, QAEngine
from core.tools import build_registry
from core.tools.base import ToolContext

log = get_logger("agent")

_CONFIRM_KEYWORDS = ("确认执行", "确认删除", "确认", "确定执行", "确定删除", "确定", "同意执行", "同意")
# 极短指令也视为确认，但必须"整句就是它"（"删除吧""可以""好的"），避免子串误伤
_CONFIRM_SHORT = ("删除", "执行", "继续", "可以", "好的", "是")
_NEGATIONS = ("不", "别", "否", "取消", "撤销", "不要", "拒绝")
# 带疑问/求列举语气的消息一律不算确认（"帮我确认一下知识库都有哪些文档？"）
_QUESTION_MARKERS = (
    "?", "？", "吗", "呢", "什么", "哪些", "哪个", "怎么", "如何", "为什么", "为啥",
    "是否", "有没有", "多少", "几", "介绍", "列出", "看看",
)
_CONFIRM_FILLERS = ("请", "帮我", "麻烦", "你", "我", "一下", "吧", "了", "的", "那", "就",
                    "现在", "立即", "马上", "，", ",", "。", ".", "！", "!", "~", " ", "\t", "\n")
_MAX_CONFIRM_LEN = 20
_PENDING_TTL = 600  # 秒：挂起操作 10 分钟内未确认自动失效


class Agent:
    def __init__(self, cfg, database: db_mod.Database, chat: ChatManager, qa_engine: QAEngine,
                 retriever=None, indexer=None, ingest=None) -> None:
        self.cfg = cfg
        self.db = database
        self.chat_mgr = chat
        self.qa = qa_engine
        self.retriever = retriever or getattr(qa_engine, "retriever", None)
        self.indexer = indexer
        self.ingest = ingest
        self._loop: AgentLoop | None = None
        self._pending: dict[int, dict] = {}  # session_id -> {"tool","args"}

    @property
    def loop(self) -> AgentLoop:
        if self._loop is None:
            self._loop = AgentLoop(
                self.cfg, self.db, self.retriever, self.qa.llm, self.indexer, self.ingest
            )
        return self._loop

    @property
    def _tools_supported(self) -> bool:
        return bool(getattr(self.qa.llm, "supports_tools", False))

    def chat(
        self,
        session_id: int,
        question: str,
        filters: dict | None = None,
        web_search: bool = False,
        agent_mode: bool | None = None,
    ) -> Iterator[tuple[str, object]]:
        """事件流：(kind, data)。kind ∈ {tool, tool_result, delta, result}。"""
        if agent_mode is None:
            agent_mode = bool((self.cfg.agent or {}).get("enabled", True))

        try:
            history = self.chat_mgr.build_llm_history(session_id)
            # 历史最后一条是刚由 app.py 保存的当前用户问题（后续会再放一次），排除以免出现两遍
            if history and history[-1]["role"] == "user":
                history = history[:-1]

            # 管理操作确认流：上一次循环要求确认，且用户本次消息是确认
            pending = self._get_pending(session_id)
            if pending and not self._pending_is_current(session_id):
                # 用户中间又聊了别的，挂起操作不再是"正在等待回答的那个问题"
                self._pending.pop(session_id, None)
                log.info("agent_pending_dropped_stale_exchange", session_id=session_id)
                pending = None
            if pending:
                if self._is_negation(question):
                    # 用户明确否定 → 取消挂起操作（拒绝=取消）
                    self._pending.pop(session_id, None)
                    log.info("agent_pending_cancelled", session_id=session_id)
                elif self._is_confirmation(question):
                    self._pending.pop(session_id, None)
                    yield from self._execute_pending(session_id, question, pending)
                    return

            if not agent_mode or not self._tools_supported:
                yield from self._classic_rag(session_id, question, history, filters, web_search)
                return

            web_enabled = web_search
            result: AnswerResult | None = None
            for kind, data in self.loop.run(
                question, history=history, filters=filters, web_search_enabled=web_enabled
            ):
                if kind == "result":
                    result = data
                yield (kind, data)

            if result is not None:
                # 保存助手消息到会话（澄清/确认问题也要保留在历史中）
                self._save_result(session_id, result)
                # 确认结果 → 注册 pending，用户下次确认后执行
                for step in result.tool_steps or []:
                    if step.get("pending_confirm"):
                        self._register_pending(
                            session_id, step["name"], step["args"], message=result.answer
                        )
        finally:
            set_trace_id(None)

    # ---------- 经典 RAG（降级路径） ----------
    def _classic_rag(
        self, session_id: int, question: str, history: list[dict],
        filters: dict | None, web_search: bool,
    ) -> Iterator[tuple[str, object]]:
        result: AnswerResult | None = None
        for item in self.qa.answer_stream(question, history=history, filters=filters):
            if isinstance(item, str):
                yield ("delta", item)
            else:
                result = item
        assert result is not None
        # 知识库拒答 → 联网兜底（对话页开关显式开启时）
        if result.refused and web_search:
            result = self._web_fallback(session_id, question, history, result)
        self._save_result(session_id, result)
        yield ("result", result)

    # ---------- 管理操作确认 ----------
    def _execute_pending(
        self, session_id: int, question: str, pending: dict,
    ) -> Iterator[tuple[str, object]]:
        """用户确认后直接执行挂起的管理操作。"""
        t0 = time.time()
        ctx = ToolContext(
            cfg=self.cfg, db=self.db, retriever=self.retriever, llm=self.qa.llm,
            indexer=self.indexer, ingest=self.ingest,
            web_search_enabled=False, confirmed=True,
        )
        registry = build_registry(ctx)
        yield ("tool", {"name": pending["tool"], "args": pending["args"], "round": 0, "confirmed": True})
        res = registry.execute(pending["tool"], pending["args"])
        result = AnswerResult(
            question=question,
            answer=res.content,
            trace_id="",
            latency_ms=int((time.time() - t0) * 1000),
            used_tools=True,
            tool_steps=[{"name": pending["tool"], "args": pending["args"], "confirmed": True, "ok": res.ok}],
        )
        self._save_result(session_id, result)
        yield ("result", result)

    def _register_pending(self, session_id: int, tool: str, args: dict, message: str = "") -> None:
        """由确认结果路由：用户在确认问题上回复后触发执行。"""
        self._pending[session_id] = {
            "tool": tool,
            "args": args,
            "ts": time.time(),
            "message": message,  # 展示给 UI 的待确认说明
        }
        log.info("agent_pending_registered", session_id=session_id, tool=tool)

    def clear_pending(self, session_id: int) -> None:
        """会话删除时回收挂起操作，避免残留导致误触发。"""
        self._pending.pop(session_id, None)

    def pending_of(self, session_id: int) -> dict | None:
        """返回当前挂起操作的展示信息（给 UI 渲染显式确认按钮用）。"""
        p = self._get_pending(session_id)
        if not p or not self._pending_is_current(session_id):
            return None
        return {
            "tool": p.get("tool"),
            "args": dict(p.get("args") or {}),
            "message": p.get("message") or "",
        }

    def resolve_pending(self, session_id: int, approve: bool) -> Iterator[tuple[str, object]]:
        """显式批准/拒绝挂起的破坏性操作（UI 按钮路径，不依赖文本关键词）。

        事件流与 chat() 一致，最后一条是 ("result", AnswerResult)。
        """
        pending = self.pending_of(session_id)
        if pending is None:
            return
        self._pending.pop(session_id, None)
        if not approve:
            result = AnswerResult(
                question="",
                answer="已取消该操作，未做任何改动。",
                clarify=True,
                trace_id="",
                latency_ms=0,
                tool_steps=[{"name": pending["tool"], "args": pending["args"], "cancelled": True}],
            )
            self._save_result(session_id, result)
            yield ("result", result)
            return
        yield from self._execute_pending(session_id, "确认执行", pending)

    def _pending_is_current(self, session_id: int) -> bool:
        """挂起操作是否仍处于"最后一次交互"中。

        只有"上一条助手消息就是在请求确认"时，用户这句回复才可能是在回答它；
        用户中间问了别的事（并已被回答）之后，就绝不能再把新消息当成确认。
        """
        try:
            msgs = self.db.get_messages(session_id)
        except Exception:  # pragma: no cover
            return True
        for m in reversed(msgs):
            if m.get("role") != "assistant":
                continue
            steps = (m.get("meta") or {}).get("tool_steps") or []
            return any(s.get("pending_confirm") for s in steps)
        return False

    def _get_pending(self, session_id: int) -> dict | None:
        p = self._pending.get(session_id)
        if not p:
            return None
        if time.time() - p.get("ts", 0) > _PENDING_TTL:
            self._pending.pop(session_id, None)
            log.info("agent_pending_expired", session_id=session_id)
            return None
        return p

    def _is_confirmation(self, question: str) -> bool:
        """严格判定"用户是否在同意执行挂起的破坏性操作"。

        历史教训：旧实现是宽泛关键词 + 子串匹配（含"好的/可以/继续/确认/删除/执行"），
        实测「帮我确认一下知识库都有哪些文档？」这类完全无关的消息会被当成同意，
        真的把文档删掉。现在要求：整句话就是在确认，且不带疑问/列举语气。
        """
        q = question.strip().rstrip("。！？!? ")
        if not q or len(q) > _MAX_CONFIRM_LEN:
            return False
        if any(n in q for n in _NEGATIONS):
            return False
        if any(m in q for m in _QUESTION_MARKERS):
            return False

        hit = next((k for k in _CONFIRM_KEYWORDS if k in q), None)
        if hit is not None and self._only_confirm_residue(q.replace(hit, "")):
            return True

        # 极短指令（"删除吧""可以""好的"）：必须整句就是它 + 礼貌填充词
        for word in _CONFIRM_SHORT:
            if q.startswith(word) and self._only_confirm_residue(q[len(word):]):
                return True
        return False

    @staticmethod
    def _only_confirm_residue(rest: str, tolerance: int = 2) -> bool:
        """去掉礼貌填充词后，剩余内容必须几乎为空 —— 说明整句就是在确认。"""
        for filler in _CONFIRM_FILLERS:
            rest = rest.replace(filler, "")
        return len(rest.strip()) <= tolerance

    def _is_negation(self, question: str) -> bool:
        q = question.strip().rstrip("。！？!? ")
        return bool(q) and any(n in q for n in _NEGATIONS)

    # ---------- 保存 & 兜底 ----------
    def _save_result(self, session_id: int, result: AnswerResult) -> None:
        meta = {
            "clarify": bool(result.clarify),
            "refused": bool(result.refused),
            "used_web": bool(result.used_web),
            "used_tools": bool(result.used_tools),
            "tool_steps": result.tool_steps or [],
        }
        self.chat_mgr.save_assistant(
            session_id,
            result.answer,
            citations=result.citations if not result.refused else None,
            trace_id=result.trace_id,
            latency_ms=result.latency_ms,
            meta=meta,
        )

    def _web_fallback(
        self, session_id: int, question: str, history: list[dict], prev: AnswerResult
    ) -> AnswerResult:
        """DuckDuckGo 搜索 + 生成，明确标注联网结果。"""
        log.info("web_search_fallback", question=question)
        try:
            from duckduckgo_search import DDGS

            with DDGS() as ddgs:
                results = list(ddgs.text(question, max_results=5))
        except Exception as e:
            log.warning("web_search_failed", error=str(e))
            return prev

        if not results:
            return prev
        refs = "\n\n".join(
            f"[{i}] {r['title']}\n{r.get('body', '')}" for i, r in enumerate(results, start=1)
        )
        prompt = (
            "以下是来自互联网搜索的结果（非知识库内容）。请基于它们回答，并标注这是联网搜索结果。\n\n"
            f"【搜索摘要】\n{refs}\n\n【用户问题】\n{question}\n\n【回答】"
        )
        try:
            answer = self.llm_complete(prompt, history)
        except Exception as e:
            log.warning("web_answer_failed", error=str(e))
            return prev

        out = AnswerResult(
            question=question,
            answer="【联网搜索结果】\n" + answer,
            used_web=True,
            trace_id=prev.trace_id,
            latency_ms=prev.latency_ms,
        )
        out.refused = False
        return out

    def llm_complete(self, prompt: str, history: list[dict]) -> str:
        res = self.qa.llm.complete(prompt, history=history, stream=False)
        if not isinstance(res, str):
            res = "".join(res)
        return res
