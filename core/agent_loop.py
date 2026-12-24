"""ReAct 式 Agent 循环：意图分流 → 多轮 Thought/Action/Observation → 护栏 → 产出。

事件协议（与 Agent.chat 一致）：
    ("tool", {"name","args","round"})         工具即将执行
    ("tool_result", {"name","summary"})       工具执行完成
    ("delta", str)                            流式文本
    ("result", AnswerResult)                  最终结果（最后一条）
"""
from __future__ import annotations

import json
import re
import time
import uuid
from typing import Iterator

from core import db as db_mod
from core.logging_setup import get_logger, set_trace_id
from core.qa_engine import AnswerResult
from core.tools import ToolContext, build_registry
from core.tools.base import ToolResult

log = get_logger("agent_loop")

_INTENT_WORDS = ("knowledge_qa", "admin", "utility", "chat", "clarify")
_INTENT_RE = re.compile("|".join(re.escape(w) for w in _INTENT_WORDS))
_INTENT_PROMPT = (
    "判断下面用户对『本地知识库助手』说的话属于哪种意图，只输出一个词（不要其它文字）：\n"
    "- knowledge_qa：需要查询/检索/总结知识库里的文档内容\n"
    "- admin：管理知识库（删除文档、查看文档列表/统计）\n"
    "- utility：纯工具需求（计算、联网搜索、询问时间日期）\n"
    "- chat：闲聊、问候、询问助手能力\n"
    "- clarify：表述含糊、缺少必要对象（如『总结一下』没说总结哪个文档）\n"
    "用户：{question}"
)


class AgentLoop:
    def __init__(self, cfg, database: db_mod.Database, retriever, llm, indexer, ingest) -> None:
        self.cfg = cfg
        self.db = database
        self.retriever = retriever
        self.llm = llm
        self.indexer = indexer
        self.ingest = ingest
        self._reg: ToolContext | None = None

    # ---------- 入口 ----------
    def run(
        self,
        question: str,
        history: list[dict] | None = None,
        filters: dict | None = None,
        web_search_enabled: bool = False,
        confirmed: bool = False,
    ) -> Iterator[tuple[str, object]]:
        t0 = time.time()
        trace_id = uuid.uuid4().hex[:12]
        set_trace_id(trace_id)

        ctx = ToolContext(
            cfg=self.cfg,
            db=self.db,
            retriever=self.retriever,
            llm=self.llm,
            indexer=self.indexer,
            ingest=self.ingest,
            web_search_enabled=web_search_enabled,
            confirmed=confirmed,
            filters=filters,
        )
        registry = build_registry(ctx)
        messages = [{"role": "system", "content": self._system_prompt(registry.describe())}]
        messages.extend(history or [])
        messages.append({"role": "user", "content": question})

        agent_cfg = self.cfg.agent or {}
        # ---------- 意图分流 ----------
        intent = "knowledge_qa"
        if agent_cfg.get("router", True):
            intent = self._classify_intent(question)

        if intent == "chat":
            yield from self._direct_answer(question, history, trace_id, t0)
            return
        if intent == "clarify" and agent_cfg.get("clarify", True):
            q = self._ask_clarify(question)
            result = AnswerResult(
                question=question,
                answer=q,
                clarify=True,
                trace_id=trace_id,
                latency_ms=int((time.time() - t0) * 1000),
            )
            yield ("result", result)
            return

        # ---------- ReAct 循环 ----------
        max_rounds = int(agent_cfg.get("max_rounds", 5))
        tool_steps: list[dict] = []
        used_web = False
        search_attempted = False  # 是否调用过知识库检索（区别于"检索了但没结果"）
        rounds_used = 0
        content = ""
        finished = False

        for round_i in range(max_rounds):
            schemas = registry.schemas()
            try:
                gen = self.llm.chat(
                    messages,
                    tools=schemas,
                    stream=True,
                    temperature=agent_cfg.get("temperature", 0.2),
                    max_tokens=agent_cfg.get("max_tokens", 2048),
                )
            except Exception as e:
                log.error("agent_llm_turn_failed", error=str(e))
                result = AnswerResult(
                    question=question,
                    answer=f"生成失败：{e}",
                    trace_id=trace_id,
                    latency_ms=int((time.time() - t0) * 1000),
                )
                yield ("result", result)
                return

            content_parts: list[str] = []
            tool_calls = None
            try:
                if isinstance(gen, dict):  # 防御：非流式路径直接返回 dict
                    content_parts.append(gen.get("content") or "")
                    tool_calls = gen.get("tool_calls")
                else:
                    for event in gen:
                        etype = event.get("type")
                        if etype == "delta":
                            text = event.get("text", "")
                            content_parts.append(text)
                            yield ("delta", text)
                        elif etype == "tool_calls":
                            tool_calls = event.get("tool_calls")
            except Exception as e:
                log.error("agent_llm_stream_failed", error=str(e))
                if content_parts:
                    # 已产出部分内容 → 当作最终答案兜底，避免整个请求丢失
                    content = "".join(content_parts)
                    finished = True
                    break
                result = AnswerResult(
                    question=question,
                    answer=f"生成失败：{e}",
                    trace_id=trace_id,
                    latency_ms=int((time.time() - t0) * 1000),
                )
                yield ("result", result)
                return

            content = "".join(content_parts)

            # 记录 assistant 消息（含工具调用）
            assistant_msg: dict = {"role": "assistant", "content": content}
            if tool_calls:
                assistant_msg["tool_calls"] = [
                    {
                        "id": tc.get("id", "") or f"call_{round_i}_{j}",
                        "type": "function",
                        "function": {
                            "name": tc["function"]["name"],
                            "arguments": tc["function"].get("arguments") or "{}",
                        },
                    }
                    for j, tc in enumerate(tool_calls)
                ]
            messages.append(assistant_msg)

            if not tool_calls:
                finished = True
                break

            # 执行工具
            for j, tc in enumerate(tool_calls):
                name = tc["function"].get("name", "")
                raw_args = tc["function"].get("arguments") or "{}"
                parse_failed = False
                try:
                    args = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args or {})
                except (ValueError, TypeError):
                    args = {}
                    parse_failed = True
                if not isinstance(args, dict):
                    args = {}
                tool_call_id = tc.get("id", "") or f"call_{round_i}_{j}"
                display_name = name or "unknown"
                yield ("tool", {"name": display_name, "args": args, "round": round_i})

                if not name or parse_failed:
                    # 名称缺失 / 参数解析失败 → 写入占位 tool 消息，保证历史消息序列合法
                    err = "工具名称缺失，无法执行。" if not name else "工具参数解析失败，请检查参数格式后重试。"
                    tool_steps.append({"name": display_name, "args": args, "ok": False, "summary": err})
                    yield ("tool_result", {"name": display_name, "summary": err})
                    messages.append({"role": "tool", "tool_call_id": tool_call_id, "content": err})
                    continue

                result = registry.execute(name, args)
                if name == "web_search":
                    used_web = used_web or result.ok
                if name == "search_kb":
                    # 只登记命中的块；"某次检索没结果"不构成拒答依据
                    # （多子查询是推荐用法，一次空结果不能否掉其它查询的结果）
                    search_attempted = True
                    ctx.citations.add(result.data.get("hits", []) or [])
                rounds_used = round_i + 1

                # 破坏性操作需用户确认 → 暂停循环
                if result.needs_confirmation:
                    log.info("agent_needs_confirmation", tool=name, args=args)
                    yield ("tool_result", {"name": name, "summary": result.content[:200], "needs_confirmation": True})
                    out = AnswerResult(
                        question=question,
                        answer=result.content,
                        clarify=True,
                        trace_id=trace_id,
                        latency_ms=int((time.time() - t0) * 1000),
                        tool_steps=tool_steps + [{"name": name, "args": args, "pending_confirm": True}],
                        used_tools=True,
                    )
                    yield ("result", out)
                    return

                summary = (result.content or "")[:300]
                tool_steps.append({"name": name, "args": args, "ok": result.ok, "summary": summary})
                yield ("tool_result", {"name": name, "summary": summary})
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tool_call_id,
                        "content": result.content,
                    }
                )

        # 达到轮数上限仍未给出最终答案 → 补一次"无工具"收尾生成。
        # 否则最后一轮取回的工具结果永远不会被综合，用户只拿到兜底话术。
        if not finished:
            if tool_steps:
                try:
                    messages.append(
                        {
                            "role": "user",
                            "content": (
                                f"已达到工具调用轮数上限（{max_rounds}）。请立刻基于以上工具返回的内容"
                                "给出最终答案，不要再调用工具；若信息不足请明确说明缺少什么。"
                            ),
                        }
                    )
                    gen = self.llm.chat(
                        messages,
                        tools=None,
                        stream=True,
                        temperature=agent_cfg.get("temperature", 0.2),
                        max_tokens=agent_cfg.get("max_tokens", 2048),
                    )
                    parts: list[str] = []
                    if isinstance(gen, dict):
                        parts.append(gen.get("content") or "")
                    else:
                        for event in gen:
                            if event.get("type") == "delta":
                                text = event.get("text", "")
                                parts.append(text)
                                yield ("delta", text)
                    content = "".join(parts) or content
                except Exception as e:
                    log.warning("final_synthesis_failed", error=str(e))
            if not content:
                content = "抱歉，我在有限的工具调用次数内未能完成该任务，请换一种问法或补充信息。"

        # ---------- grounding 护栏（双保险拒答，语义与经典路径一致） ----------
        grounding = ctx.citations.ordered()
        ranked = sorted(grounding, key=lambda h: h.cosine, reverse=True)
        refused, reason = False, ""
        cfg_r = self.cfg.refusal or {}
        abs_th = cfg_r.get("absolute_threshold", 0.62)
        margin = cfg_r.get("margin", 0.10)
        # 需要"知识库有据"的只有知识问答意图；管理/工具/闲聊不该被拒答。
        # 关掉意图分流时无法判断意图，退化为"检索过才校验"，避免把闲聊也拒掉。
        guard_kb = (intent == "knowledge_qa") if agent_cfg.get("router", True) else search_attempted
        if guard_kb and not used_web:
            if ranked:
                top1 = ranked[0].cosine
                if top1 < abs_th:
                    diff = (ranked[0].cosine - ranked[1].cosine) if len(ranked) > 1 else 0.0
                    if diff < margin:
                        refused = True
                        reason = f"相关内容置信度过低（Top-1 余弦 {top1:.2f}），为避免臆造已拒答。"
            elif search_attempted:
                refused = True
                reason = "知识库中未找到相关信息。"
            elif agent_cfg.get("require_kb_grounding", True):
                # 关键：模型一次检索都没做就直接作答时，绝不能放行——
                # 否则整条拒答护栏等于不存在，答案完全无据可查。
                # 若确实需要"允许模型不检索直接回答"，把它设为 false。
                refused = True
                reason = "未能从知识库检索到依据（模型未调用检索工具），为避免臆造已拒答。"

        result = AnswerResult(
            question=question,
            answer=reason if refused else content,
            refused=refused,
            refuse_reason=reason,
            hits=grounding,
            trace_id=trace_id,
            latency_ms=int((time.time() - t0) * 1000),
            stages={"tool_rounds": rounds_used, "tool_calls": len(tool_steps)},
            citations=self._citations_from_hits(grounding, limit=self.cfg.agent.get("max_citations", 20)),
            used_web=used_web,
            used_tools=bool(tool_steps),
            tool_steps=tool_steps,
        )
        log.info(
            "agent_completed",
            trace_id=trace_id,
            refused=refused,
            rounds=rounds_used,
            tool_calls=len(tool_steps),
            hits=len(grounding),
            used_web=used_web,
            ms=result.latency_ms,
        )
        yield ("result", result)

    # ---------- 直接回答（闲聊） ----------
    def _direct_answer(self, question, history, trace_id, t0) -> Iterator[tuple[str, object]]:
        parts: list[str] = []
        try:
            gen = self.llm.complete(question, history=history, stream=True)
            if isinstance(gen, str):
                parts.append(gen)
                yield ("delta", gen)
            else:
                for chunk in gen:
                    parts.append(chunk)
                    yield ("delta", chunk)
        except Exception as e:
            parts.append(f"（生成失败：{e}）")
            yield ("delta", parts[-1])
        result = AnswerResult(
            question=question,
            answer="".join(parts),
            trace_id=trace_id,
            latency_ms=int((time.time() - t0) * 1000),
            used_tools=False,
        )
        yield ("result", result)

    # ---------- 意图分流 / 澄清 ----------
    def _classify_intent(self, question: str) -> str:
        try:
            out = self.llm.complete(_INTENT_PROMPT.format(question=question), stream=False)
            if not isinstance(out, str):
                out = "".join(out)
            found = _INTENT_RE.findall(out.lower())
            return found[0] if found else "knowledge_qa"
        except Exception:
            return "knowledge_qa"

    def _ask_clarify(self, question: str) -> str:
        prompt = (
            f"用户请求：{question}。该请求缺少必要信息（如没说清楚针对哪个文档/主题/时间范围）。"
            "请生成一句不超过 40 字的追问，明确指出最关键的缺失信息。只输出追问本身，不要其它文字。"
        )
        try:
            out = self.llm.complete(prompt, stream=False)
            if not isinstance(out, str):
                out = "".join(out)
            return out.strip()
        except Exception:
            return "您的请求信息不太完整，能否补充说明具体想针对哪个文档或主题？"

    # ---------- 工具 ----------
    def _system_prompt(self, tool_desc: str) -> str:
        return (
            "你是 YannickVault 的知识工作助手（Agent），通过工具操作本地知识库来完成任务。\n\n"
            "可用工具：\n"
            f"{tool_desc}\n\n"
            "工作原则：\n"
            "1. 纯闲聊直接回答，不要调用工具。\n"
            "2. 需要知识库信息时调用 search_kb；复杂问题拆成多个子查询多次调用，综合后再回答。\n"
            "3. 确认文档是否存在用 list_docs；要某文档全貌用 get_doc_summary；对比两份文档用 compare_docs。\n"
            "4. 涉及计算用 calculate；需要最新信息且联网已开启时用 web_search。\n"
            "5. 回答必须基于工具返回内容，并在引用处标注 [1][2] 编号；找不到相关信息时明确说明"
            "『知识库中没有找到相关信息』。\n"
            "6. 删除等破坏性操作必须先征求用户确认，确认前绝不执行。\n"
            "7. 用户请求对象不明确时（如『总结一下』没说哪个文档），直接向用户追问澄清，不要臆测。\n"
            f"8. 工具调用轮数上限 {int(self.cfg.agent.get('max_rounds', 5))}，达到上限必须停止并基于已有信息回答。"
        )

    @staticmethod
    def _citations_from_hits(hits, limit: int | None = None) -> list[dict]:
        """把命中转成引用列表。编号必须与工具返回给模型的编号一致。

        hits 来自 CitationRegistry（按登记顺序 = 模型看到的编号顺序），
        因此这里的 i 就是从 1 开始、与模型引用同一套编号。
        """
        items = hits if limit is None else hits[:limit]
        out = []
        for i, h in enumerate(items, 1):
            text = (h.parent.text if h.parent else h.leaf.text)[:300]
            out.append(
                {
                    "id": i,
                    "file_name": h.file_name,
                    "page": h.page,
                    "chunk_index": h.chunk_index,
                    "text": text,
                    "similarity": round(h.cosine, 4),
                    "chunk_id": h.chunk_id,
                    "doc_id": h.doc_id,
                }
            )
        return out
