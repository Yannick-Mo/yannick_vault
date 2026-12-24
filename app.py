"""YannickVault —— Streamlit 主入口。运行：streamlit run app.py"""
from __future__ import annotations

import math
import statistics
import time
import uuid
from pathlib import Path

import streamlit as st

from config import Config, get_config
from core.logging_setup import get_logger, get_trace_id, setup_logging
from core.services import Services

log = get_logger("app")

st.set_page_config(page_title="YannickVault 智能知识库", page_icon="📚", layout="wide")

_CSS = """
<style>
[data-testid="stChatMessage"]:has(> [data-testid="stChatMessageAvatarUser"]) {
    flex-direction: row-reverse;
    background: transparent !important;
}
[data-testid="stChatMessage"]:has(> [data-testid="stChatMessageAvatarUser"]) > [data-testid="stChatMessageContent"] {
    flex-grow: 0;
    flex-shrink: 0;
    margin: 0;
    width: fit-content;
    max-width: min(85%, 900px);
    background-color: rgba(150, 150, 150, 0.25);
    border-radius: 14px;
    padding: 12px 20px;
}
[data-testid="stChatMessage"]:has(> [data-testid="stChatMessageAvatarUser"]) > [data-testid="stChatMessageContent"] > div {
    width: auto;
}
[data-testid="stBottom"] {
    background: linear-gradient(to top, rgba(128,128,128,0.15), rgba(128,128,128,0.0));
}
[data-testid="stBottom"] [data-testid="stBottomBlockContainer"] {
    width: 100%;
    margin: 0 auto;
    padding-top: 6px;
    padding-bottom: 8px;
    padding-left: 80px;
    padding-right: 80px;
}
[data-testid="stBottom"] [data-testid="stForm"] {
    border: 1px solid rgba(128, 128, 128, 0.28);
    border-radius: 8px;
    background: rgba(255, 255, 255, 0.07);
    box-shadow: 0 4px 24px rgba(0, 0, 0, 0.12);
    padding: 10px;
}
[data-testid="stBottom"] [data-testid="stForm"] > div {
    gap: 10px;
}
/* 输入区：透明无边框，自动增高 */
[data-testid="stBottom"] [data-testid="stTextArea"] textarea,
[data-testid="stBottom"] input {
    background: transparent !important;
    border: none !important;
    box-shadow: none !important;
    resize: none !important;
    font-size: 15px;
    line-height: 1.5;
    padding: 8px !important;
}
[data-testid="stBottom"] [data-testid="stTextArea"]:focus-within [data-testid="stTextAreaRootElement"] {
    border-color: rgba(220, 220, 220, 0.5) !important;
    box-shadow: none !important;
}
/* 底部按钮行 */
[data-testid="stBottom"] [data-testid="stHorizontalBlock"]:last-of-type {
    align-items: center;
    gap: 6px !important;
    padding-top: 2px;
}
/* 开关胶囊化 */
[data-testid="stBottom"] [data-testid="stToggle"] {
    display: flex;
    align-items: center;
}
[data-testid="stBottom"] [data-testid="stToggle"] label {
    display: flex;
    align-items: center;
    gap: 4px;
    border: 1px solid rgba(128, 128, 128, 0.25);
    border-radius: 999px;
    padding: 3px 12px;
    font-size: 13px;
    cursor: pointer;
    background: rgba(255, 255, 255, 0.05);
    transition: background 0.15s, border-color 0.15s;
}
[data-testid="stBottom"] [data-testid="stToggle"] button[role="switch"][aria-checked="true"],
[data-testid="stBottom"] [data-testid="stToggle"] button[aria-checked="true"] {
    background: rgba(80, 140, 255, 0.25);
    border-color: rgba(80, 140, 255, 0.6);
}
/* 发送按钮：圆角矩形，显示文字 */
[data-testid="stBottom"] [data-testid="stFormSubmitButton"] button {
    border-radius: 8px;
    background: rgba(80, 140, 255, 0.85);
    color: #fff;
    font-size: 14px;
    font-weight: 500;
    padding: 0 16px;
    display: flex;
    align-items: center;
    justify-content: center;
    border: none !important;
}
[data-testid="stBottom"] [data-testid="stFormSubmitButton"] button:hover {
    background: rgba(80, 140, 255, 1);
}
</style>
"""
st.markdown(_CSS, unsafe_allow_html=True)


@st.cache_resource
def _services() -> Services:
    cfg = get_config()
    setup_logging(cfg.logs_dir)
    return Services(cfg)


def get_services() -> Services:
    return _services()


# ============================================================ 缓存
# 连接型对象（Services / Database）只能 cache_resource（见上），
# 纯数据查询用 cache_data + TTL，避免每次 rerun 重复扫表。
@st.cache_data(ttl=30, show_spinner=False)
def _cached_stats() -> dict:
    return get_services().db.stats()


@st.cache_data(ttl=30, show_spinner=False)
def _cached_indexed_names() -> list[str]:
    """已索引文件名列表，供对话页的检索筛选器使用。"""
    files = get_services().db.list_files(status="indexed")
    return sorted({getattr(f, "source_name", None) or f.name for f in files})


@st.cache_data(ttl=30, show_spinner=False)
def _cached_chunk_counts() -> dict[int, int]:
    """每个文档的叶块数：一次查询代替逐行 count_doc_chunks 的 N+1。"""
    return get_services().db.chunk_counts_by_doc()


def _invalidate_caches() -> None:
    """数据变更（导入 / 重建 / 删除）后清缓存，避免界面继续显示旧值。"""
    _cached_stats.clear()
    _cached_indexed_names.clear()
    _cached_chunk_counts.clear()


def _web_search_default() -> bool:
    """新会话中「智能搜索」开关的默认值，取自设置页的开关配置。"""
    return bool((get_config().web_search or {}).get("enabled", False))


def _init_session() -> None:
    st.session_state.setdefault("current_session", None)
    # 挂起确认：Agent 的挂起状态在 rerun / 服务重载之间可能丢失，故另存一份展示信息
    st.session_state.setdefault("pending_notice", None)
    # 智能搜索开关用固定 key：只有重置 session_state 才能改变它（value= 在首次渲染后不再生效）
    st.session_state.setdefault("web_search_toggle", _web_search_default())


# ============================================================ 页面
# 首页 / 导入
def page_import() -> None:
    st.title("📥 导入与管理")
    svc = get_services()
    stats = _cached_stats()
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("已索引文档", stats["files"].get("indexed", 0))
    c2.metric("向量块", stats["chunks"])
    c3.metric("失败/待重试", stats["files"].get("failed", 0) + stats["files"].get("embedding_failed", 0))
    c4.metric("重复", stats["files"].get("duplicate", 0))

    tab_up, tab_dir, tab_retry = st.tabs(["上传文件", "目录导入", "失败重试"])

    with tab_up:
        st.subheader("上传文档")
        exts = svc.cfg.ingest.get("allowed_exts", [])
        files = st.file_uploader(
            f"支持格式：{', '.join(exts)}", type=[e.lstrip('.') for e in exts], accept_multiple_files=True
        )
        if files and st.button("开始上传并索引", key="upload_btn"):
            paths, names = [], []
            for f in files:
                raw = svc.cfg.raw_dir / f"{uuid.uuid4().hex}{Path(f.name).suffix.lower()}"
                raw.write_bytes(f.getbuffer())
                paths.append(raw)
                names.append(Path(f.name).name)
            _run_ingest(svc, paths, names)

    with tab_dir:
        st.subheader("目录导入")
        directory = st.text_input("要扫描的目录路径", placeholder=r"D:\docs")
        if directory and st.button("扫描并索引", key="dir_btn"):
            p = Path(directory.strip().strip('"'))
            if p.is_dir():
                files = svc.ingest.scan_dir(p)
                if not files:
                    st.info("该目录下没有支持的文件。")
                else:
                    st.write(f"发现 {len(files)} 个文件，开始索引…")
                    _run_ingest(svc, files)
            else:
                st.error("目录不存在，请检查路径。")

    with tab_retry:
        st.subheader("断点续传")
        pending = svc.db.files_needing_index()
        st.write(f"待处理（含失败）文件：{len(pending)}")
        if pending and st.button("重试全部失败任务", key="retry_btn"):
            _run_ingest(svc, [Path(f.path) for f in pending])


def _run_ingest(svc: Services, paths: list[Path], source_names: list[str] | None = None) -> None:
    """分批处理并展示进度。source_names 与 paths 一一对应（上传时保留原名）。

    批次大小取嵌入并发数：批内仍并发嵌入，每批返回后立即刷新进度条，
    避免整批（原为固定 25）返回前界面长时间没有任何反馈。
    """
    total = len(paths)
    batch_size = max(1, int(svc.cfg.ingest.get("workers", 8)))
    prog = st.progress(0.0)
    status_box = st.empty()
    done = 0
    ok = fail = dup = skip = 0
    failures: list[dict] = []  # 跨批次累积，最后统一展示失败明细（原来只保留最后一批）
    for i in range(0, total, batch_size):
        batch = paths[i : i + batch_size]
        names = source_names[i : i + batch_size] if source_names else None
        results = svc.ingest.ingest_paths(batch, names)
        for r in results:
            s = r.get("status")
            if s == "indexed":
                ok += 1
            elif s == "failed" or s == "embedding_failed":
                fail += 1
                failures.append(r)
            elif s == "duplicate":
                dup += 1
            else:
                skip += 1
            done += 1
        prog.progress(min(1.0, done / total) if total else 1.0)
        status_box.write(f"已处理 {done}/{total}：成功 {ok}，失败 {fail}，重复 {dup}，跳过 {skip}")
    status_box.write(f"✅ 完成：成功 {ok}，失败 {fail}，重复 {dup}，跳过 {skip}")
    if failures:
        with st.expander(f"失败明细 ({len(failures)})"):
            for r in failures:
                st.write(f"- `{r['path']}`：{r.get('error')}")
    _invalidate_caches()


# ============================================================ 挂起操作确认
def _clear_pending_state() -> None:
    """清掉「上次回答要求确认」的会话状态（会话切换 / 删除 / 确认完成时调用）。"""
    st.session_state.pending_notice = None


def _pending_of(svc: Services, session_id: int) -> dict | None:
    """读取 Agent 的挂起操作；接口缺失时降级为「无挂起」，不拖垮对话页。"""
    fn = getattr(svc.agent, "pending_of", None)
    if not callable(fn):
        return None
    return fn(session_id)


def _pending_target(p: dict) -> str:
    """取出挂起操作的展示目标（文档名 / 路径），取不到时回退到参数摘要。

    注意：工具步骤 / 挂起信息里的顶层 "name" 是工具名，不能当作目标文档名。
    """
    for key in ("label", "display", "doc_name", "file_name", "target", "path", "title"):
        v = p.get(key)
        if v:
            return str(v)
    args = p.get("args") or {}
    for key in ("file_name", "doc_name", "name", "path", "doc", "title", "doc_id", "file_id", "query"):
        v = args.get(key)
        if v not in (None, ""):
            return str(v)
    return _short_json(args) or "（未提供目标）"


def _reindex_with_progress(svc: Services) -> list[dict]:
    """执行重建索引并展示进度：progress_cb 由 IngestEngine 逐个文档回调。"""
    prog = st.progress(0.0)
    status_box = st.empty()

    def _on_progress(done: int, total: int, item: dict) -> None:
        prog.progress(min(1.0, done / total) if total else 1.0)
        name = item.get("path", "") if isinstance(item, dict) else ""
        status_box.write(f"重建中 {done}/{total}：{name}")

    try:
        return svc.reindex_all(progress_cb=_on_progress)
    finally:
        prog.empty()
        status_box.empty()


def _render_pending_confirm(svc: Services, session_id: int) -> None:
    """破坏性操作的显式确认区：展示待执行操作并提供确认 / 取消按钮。

    这条路径不再依赖聊天文本的关键词匹配（「帮我确认一下…」曾会误触发删除）。
    """
    notice = st.session_state.get("pending_notice")
    if notice and notice.get("session_id") != session_id:
        _clear_pending_state()  # 会话已切换，清掉上一个会话的确认提示
        notice = None

    pending = _pending_of(svc, session_id)
    if not pending:
        if notice:
            st.info("上一次的破坏性操作已失效（超时或已处理），如需执行请重新发起。")
            _clear_pending_state()
        return

    tool = str(pending.get("tool", "未知操作"))
    message = str(pending.get("message") or "").strip()
    st.warning(
        f"⚠️ 有待确认的破坏性操作：`{tool}`\n\n"
        + (f"{message}\n\n" if message else "")
        + f"目标：{_pending_target(pending)}\n\n"
        f"参数：{_short_json(pending.get('args') or {})}"
    )
    c1, c2 = st.columns(2)
    if c1.button("✅ 确认执行", key="pending_approve", type="primary", width="stretch"):
        _resolve_pending(svc, session_id, True)
    if c2.button("❌ 取消", key="pending_cancel", width="stretch"):
        _resolve_pending(svc, session_id, False)


def _resolve_pending(svc: Services, session_id: int, approve: bool) -> None:
    """显式批准 / 拒绝挂起操作，并复用对话页的渲染逻辑展示返回的事件流。"""
    result_box: dict = {}
    answer_parts: list[str] = []
    answer_holder = st.empty()
    with st.status(
        "正在执行挂起操作…" if approve else "正在取消挂起操作…", expanded=True
    ) as status:
        for kind, data in svc.agent.resolve_pending(session_id, approve):
            if kind == "tool":
                status.write(f"🔧 `{data['name']}`{_fmt_args(data.get('args', {}))}")
            elif kind == "delta":
                answer_parts.append(data)
                answer_holder.markdown("".join(answer_parts))
            elif kind == "result":
                result_box["result"] = data
        status.update(label="✅ 已执行" if approve else "❌ 已取消")
    answer_holder.empty()
    _clear_pending_state()
    result = result_box.get("result")
    if result is not None:
        _render_message(_message_from_result(result))
    else:
        st.info("挂起操作已失效（超时或已被处理），请重新发起。")


def _fmt_args(args: dict) -> str:
    """工具参数摘要：最多展示 4 个键。"""
    if not args:
        return ""
    s = ", ".join(f"{k}={v}" for k, v in list(args.items())[:4])
    return f"({s})" + ("…" if len(args) > 4 else "")


def _message_from_result(result) -> dict:
    """把 AnswerResult 转成 _render_message 认得的消息字典（对话页与确认流共用）。"""
    return {
        "role": "assistant",
        "content": result.answer,
        "citations": result.citations,
        "refused": result.refused,
        "used_web": result.used_web,
        "used_tools": result.used_tools,
        "clarify": result.clarify,
        "tool_steps": result.tool_steps,
    }


def _failure_hint(svc: Services, e: Exception, trace_id: str | None) -> str:
    """按异常类型给出排查方向（原来所有失败都归因为「Provider 未配置」，会误导排查）。"""
    low = f"{type(e).__name__} {e}".lower()
    # 认证/鉴权类关键词（不用裸 "auth" / "permission"，避免误伤含这些子串的文件名或权限错误）
    if any(k in low for k in ("401", "403", "authenticat", "unauthorized", "forbidden",
                              "api key", "api_key", "invalid token", "credential")):
        reason = "LLM Provider 认证失败：请到「设置」页确认 API Key 与模型配置。"
    elif isinstance(e, (TimeoutError, ConnectionError)) or any(
        k in low for k in ("timeout", "timed out", "connection", "connect", "ssl", "dns",
                           "unreachable", "network", "proxy")
    ):
        reason = "网络或对端服务异常（超时 / 连接失败）：请检查网络、代理与 Provider 地址。"
    else:
        reason = "生成过程抛出异常：请按下方 trace_id 检索日志定位，或查看日志目录。"
    tid_line = f"\n\ntrace_id：`{trace_id}`" if trace_id else "\n\n（本次异常未产生 trace_id）"
    return (
        f"⚠️ 生成失败（{type(e).__name__}）：{e}\n\n"
        f"{reason}{tid_line}\n\n日志目录：`{svc.cfg.logs_dir}`"
    )


# 对话
def page_chat() -> None:
    st.title("💬 对话")
    svc = get_services()
    _init_session()

    sessions = svc.chat.list_sessions()
    with st.sidebar:
        st.header("会话")
        if st.button("➕ 新建会话"):
            sid = svc.chat.create()
            st.session_state.current_session = sid
            # 固定 key 的 toggle 只能通过 session_state 重置，否则设置页的默认值不会生效
            st.session_state["web_search_toggle"] = _web_search_default()
            _clear_pending_state()
            st.rerun()
        if sessions:
            labels = {f"#{s['id']} {s['title']}": s["id"] for s in sessions}
            sel = st.selectbox("历史会话", list(labels), label_visibility="collapsed")
            if sel and labels[sel] != st.session_state.current_session:
                st.session_state.current_session = labels[sel]
                _clear_pending_state()
                st.rerun()
            if st.button("🗑 删除当前会话", width="stretch"):
                if st.session_state.current_session:
                    svc.agent.clear_pending(st.session_state.current_session)
                    svc.chat.delete(st.session_state.current_session)
                    st.session_state.current_session = None
                    _clear_pending_state()
                    st.rerun()

        # 文件筛选
        selected_files = st.multiselect("仅检索以下文档（空=全部）", _cached_indexed_names())

    if st.session_state.current_session is None:
        st.session_state.current_session = svc.chat.create("新对话")

    session_id = st.session_state.current_session
    for m in svc.chat.get_history(session_id):
        _render_message(m)

    # 破坏性操作的显式确认区（由 Agent 的挂起状态驱动，不依赖聊天文本关键词）
    _render_pending_confirm(svc, session_id)

    filters = {"file_names": selected_files} if selected_files else None

    submitted = False
    prompt = ""
    with st.bottom:
        with st.form("chat_form", clear_on_submit=True):
            prompt = st.text_area(
                "输入",
                label_visibility="collapsed",
                placeholder="给 YannickVault 发送消息…",
                height=None,
            )
            b1, b2, b3 = st.columns([3, 3, 1])
            web_on = b1.toggle("智能搜索", key="web_search_toggle",
                               help="联网搜索：开启后 Agent 可用 DuckDuckGo 联网兜底；问题文本会发送到外部搜索服务。")
            agent_mode = b2.toggle("Agent 模式", value=bool((svc.cfg.agent or {}).get("enabled", True)),
                                   help="开启：ReAct 工具编排（检索/总结/对比/计算/管理）。关闭：经典单轮 RAG。")
            submitted = b3.form_submit_button("发送", width="stretch")

        import streamlit.components.v1 as components
        components.html(
            """
            <script>
              (function() {
                function attach() {
                  var ta = parent.document.querySelector('[data-testid="stBottom"] textarea');
                  if (!ta) return;
                  ta.removeEventListener('keydown', attach._h);
                  attach._h = function (e) {
                    if (e.key === 'Enter' && !e.shiftKey) {
                      e.preventDefault();
                      var btn = parent.document.querySelector('[data-testid="stBottom"] [data-testid="stFormSubmitButton"] button');
                      if (btn) btn.click();
                    }
                  };
                  ta.addEventListener('keydown', attach._h);
                }
                attach();
                new MutationObserver(attach).observe(
                  document.querySelector('[data-testid="stBottom"]') || document.body,
                  { childList: true, subtree: true }
                );
              })();
            </script>
            """,
            height=0,
            width=0,
        )

    if submitted and prompt.strip():
        svc.chat.save_user(session_id, prompt)
        _render_message({"role": "user", "content": prompt})

        tool_events: list[dict] = []
        answer_parts: list[str] = []
        result_box: dict = {}
        trace_id: str | None = None
        status_holder = st.empty()
        answer_holder = st.empty()

        try:
            # 长任务反馈：st.status 持续显示「思考中」与工具调用进度（原来整段生成没有任何状态提示）
            with st.status("思考中…", expanded=True) as chat_status:
                for kind, data in svc.agent.chat(
                    session_id, prompt, filters=filters, web_search=web_on, agent_mode=agent_mode
                ):
                    # Agent 在请求内设置 trace_id、结束时清空，故在循环中即时捕获
                    trace_id = get_trace_id() or trace_id
                    if kind == "tool":
                        tool_events.append(data)
                        line = f"🔧 正在调用工具：`{data['name']}`{_fmt_args(data.get('args', {}))}"
                        status_holder.caption(line)
                        chat_status.update(label=line)
                    elif kind == "delta":
                        answer_parts.append(data)
                        answer_holder.markdown("".join(answer_parts))
                        if len(answer_parts) == 1:
                            chat_status.update(label="正在生成回答…")
                    elif kind == "result":
                        result_box["result"] = data
                chat_status.update(label=f"✅ 回答完成（工具调用 {len(tool_events)} 次）")
            status_holder.empty()
            answer_holder.empty()
        except Exception as e:
            status_holder.empty()
            answer_holder.empty()
            # 按异常类型分流提示；并且不再 st.rerun()，否则刚写入的错误会被立刻清掉
            text = _failure_hint(svc, e, trace_id)
            log.error("chat_failed", session_id=session_id, error=str(e), exc_info=True)
            svc.chat.save_assistant(session_id, text)
            _render_message({"role": "assistant", "content": text})

        result = result_box.get("result")
        if result is not None:
            _render_message(_message_from_result(result))
            steps = result.tool_steps or []
            if any(step.get("pending_confirm") for step in steps):
                # 记录「本次回答要求确认破坏性操作」，确认区据此在 rerun 后继续可见
                pend = next(s for s in steps if s.get("pending_confirm"))
                st.session_state.pending_notice = {
                    "session_id": session_id,
                    "text": f"`{pend.get('name')}` {_pending_target(pend)}",
                }
            else:
                _clear_pending_state()
            st.rerun()


def _render_message(m: dict) -> None:
    meta = m.get("meta") or {}
    clarify = m.get("clarify", meta.get("clarify", False))
    refused = m.get("refused", meta.get("refused", False))
    used_web = m.get("used_web", meta.get("used_web", False))
    tool_steps = m.get("tool_steps") or meta.get("tool_steps") or []
    role = m.get("role", "user")
    with st.chat_message(role):
        content = m.get("content", "")
        if clarify:
            st.caption("❓ 待澄清")
        st.markdown(content)
        if refused:
            st.caption("⚠️ 已拒答（知识库中未找到足够可信内容）")
        if used_web:
            st.caption("🌐 含联网搜索结果")
        if tool_steps:
            rows = []
            for ev in tool_steps:
                rows.append(f"- 🔧 `{ev['name']}`({_short_json(ev.get('args', {}))})"
                            + (f" ✅ {ev.get('summary', '')[:60]}" if ev.get("ok") else " ⚠️"))
            with st.expander(f"🤖 工具调用 ({len(rows)})"):
                for r in rows:
                    st.markdown(r)
        citations = m.get("citations") or []
        if citations:
            with st.expander(f"📎 引用 ({len(citations)})"):
                for c in citations:
                    st.markdown(
                        f"**[{c['id']}] 《{c['file_name']}》**"
                        + (f" 第{c['page']}页" if c.get("page") else "")
                        + f"  · 相似度 {c['similarity']:.2f}"
                    )
                    st.caption(c["text"])


def _short_json(v) -> str:
    if not v:
        return ""
    try:
        import json

        s = json.dumps(v, ensure_ascii=False)
        return s[:80] + ("…" if len(s) > 80 else "")
    except Exception:
        return str(v)[:80]


# 知识库
def page_library() -> None:
    st.title("🗂 知识库")
    svc = get_services()

    c1, c2 = st.columns([3, 1])
    _STATUS_LABELS = {"全部": None, "已索引": "indexed", "待处理": "pending", "失败": "failed",
                      "嵌入失败": "embedding_failed", "重复": "duplicate"}
    status_filter = c1.selectbox("状态筛选", list(_STATUS_LABELS))
    if c2.button("🔄 重建索引", help="删除 ChromaDB 并从 SQLite 重建全部向量"):
        results = _reindex_with_progress(svc)
        # 成功数只统计 status == indexed（duplicate / skipped 不算成功）
        ok = sum(1 for r in results if r.get("status") == "indexed")
        failed = [r for r in results if r.get("status") in ("failed", "embedding_failed")]
        _invalidate_caches()
        st.success(f"重建完成（成功 {ok}，失败 {len(failed)}）")
        for r in failed[:20]:
            st.write(f"- `{r['path']}`：{r.get('error')}")
        # 不调用 st.rerun()：否则上面的成功 / 失败明细会被立刻清掉；下方列表本就会重新查询

    status = _STATUS_LABELS[status_filter]
    files = svc.db.list_files(status=status, limit=500)
    if not files:
        st.info("知识库为空，请到「导入」页上传文档。")
        return

    def _display(f) -> str:
        return getattr(f, "source_name", None) or f.name

    _ST_CN = {"indexed": "已索引", "pending": "待处理", "failed": "失败",
              "embedding_failed": "嵌入失败", "duplicate": "重复"}
    chunk_counts = _cached_chunk_counts()  # 一次查询，替代逐行 count_doc_chunks 的 N+1
    data = [
        {
            "id": f.id,
            "文件名": _display(f),
            "状态": _ST_CN.get(f.status, f.status),
            "块数": chunk_counts.get(f.id, 0),
            "错误": (f.error_msg or "")[:60],
        }
        for f in files
    ]
    st.dataframe(data, width="stretch", hide_index=True)

    st.subheader("删除文档")
    del_labels = {f"{_display(f)} (#{f.id})": f.id for f in files}
    sel = st.selectbox("选择要删除的文档（级联删除向量与块）", list(del_labels))
    target = next(f for f in files if f.id == del_labels[sel])
    confirm_del = st.checkbox(
        f"确认永久删除《{_display(target)}》及其全部 {chunk_counts.get(target.id, 0)} 个向量块？",
        key="confirm_del",
    )
    if st.button("🗑 删除", type="primary"):
        if not confirm_del:
            st.warning("请勾选上方确认框后再删除。")
        else:
            svc.ingest.delete_file(target.id)
            _invalidate_caches()
            st.success(f"已删除：{_display(target)}")
            st.rerun()


# 设置
def page_settings() -> None:
    st.title("⚙️ 设置")
    svc = get_services()
    cfg = svc.cfg

    with st.expander("模型配置（修改后自动生效）", expanded=True):
        emb_labels = {"硅基流动（推荐）": "siliconflow", "OpenAI": "openai", "本地模型": "local"}
        rer_labels = {"关闭": "none", "硅基流动（推荐）": "siliconflow", "Jina": "jina", "Cohere": "cohere", "本地模型": "local"}
        llm_labels = {"DeepSeek/OpenAI 兼容 API": "api", "本地 Ollama": "ollama"}
        emb_cur = cfg.embedding.get("provider", "siliconflow")
        rer_cur = cfg.rerank.get("provider", "none")
        llm_cur = cfg.llm.get("provider", "api")

        def _idx(values: list, current) -> int:
            """配置里的 provider 可能不在界面选项里（手工编辑 settings.yaml、
            自定义 Provider、或测试注入），此时不能直接 .index() 崩掉整个设置页。"""
            return values.index(current) if current in values else 0

        emb = st.selectbox("嵌入模型", list(emb_labels),
                           index=_idx(list(emb_labels.values()), emb_cur))
        rer = st.selectbox("重排模型", list(rer_labels),
                           index=_idx(list(rer_labels.values()), rer_cur))
        llm = st.selectbox("大语言模型", list(llm_labels),
                           index=_idx(list(llm_labels.values()), llm_cur))
        missing = [n for n, cur, labels in (("嵌入", emb_cur, emb_labels),
                                            ("重排", rer_cur, rer_labels),
                                            ("大语言模型", llm_cur, llm_labels))
                   if cur not in labels.values()]
        if missing:
            st.warning(
                f"当前配置的 {'、'.join(missing)} provider 不在界面选项里"
                "（settings.yaml 里可能是自定义值）。上方下拉框显示为默认项，"
                "若点击「保存模型配置」会把默认值写回配置，请注意。"
            )
        # 配置里的维度可能超出控件范围（小维度本地模型 / 手工编辑），夹紧避免整页崩溃
        dim_now = max(64, min(8192, int(cfg.embedding.get("dim", 1024) or 1024)))
        dim = st.number_input("嵌入维度", min_value=64, max_value=8192, value=dim_now)
        if st.button("保存模型配置", width="stretch"):
            cfg.embedding["provider"] = emb_labels[emb]
            cfg.embedding["dim"] = int(dim)
            cfg.rerank["provider"] = rer_labels[rer]
            cfg.llm["provider"] = llm_labels[llm]
            _save_settings(cfg)
            svc.reload_providers()
            stored_dim = svc.db.get_meta("embedding_dim")
            if stored_dim and int(stored_dim) != int(dim):
                # 只置状态位：重建按钮渲染到顶层，否则嵌在 if 里的按钮下次 rerun 就消失、点击会丢
                st.session_state.rebuild_dim_needed = {"stored": int(stored_dim), "current": int(dim)}
            else:
                st.session_state.rebuild_dim_needed = None
                st.success("已保存并重载。")

        # 与上面的「保存模型配置」同级渲染，保证状态位存在期间按钮始终可见
        dimension_mismatch = st.session_state.get("rebuild_dim_needed")
        if dimension_mismatch:
            st.warning(
                f"嵌入维度由 {dimension_mismatch['stored']} 变为 {dimension_mismatch['current']}，"
                "现有向量已失效，必须重建索引后才能正确检索。"
            )
            if st.button("⚡ 一键重建索引", key="rebuild_dim_btn", width="stretch"):
                results = _reindex_with_progress(svc)
                ok = sum(1 for r in results if r.get("status") == "indexed")
                failed = [r for r in results if r.get("status") in ("failed", "embedding_failed")]
                _invalidate_caches()
                st.session_state.rebuild_dim_needed = None
                st.success(f"重建完成（成功 {ok}，失败 {len(failed)}）")
                for r in failed[:20]:
                    st.write(f"- `{r['path']}`：{r.get('error')}")

    with st.expander("检索与拒答阈值（即时生效）"):
        c1, c2, c3 = st.columns(3)
        rw = c1.slider("查询改写阈值", 0.3, 0.95, float(cfg.retrieval.get("query_rewrite_threshold", 0.62)), 0.01)
        abs_th = c2.slider("拒答绝对阈值", 0.3, 0.95, float(cfg.refusal.get("absolute_threshold", 0.62)), 0.01)
        margin = c3.slider("拒答分差阈值", 0.0, 0.5, float(cfg.refusal.get("margin", 0.10)), 0.01)
        if st.button("保存阈值", width="stretch"):
            cfg.retrieval["query_rewrite_threshold"] = rw
            cfg.refusal["absolute_threshold"] = abs_th
            cfg.refusal["margin"] = margin
            _save_settings(cfg)
            st.success("已保存。")

    with st.expander("其他开关"):
        ocr = st.checkbox("启用 OCR（扫描件，需系统 Tesseract）", value=cfg.ingest.get("ocr_enabled", False))
        web = st.checkbox("新建会话默认开启联网搜索", value=cfg.web_search.get("enabled", False),
                          help="仅决定新会话中对话页「智能搜索」开关的默认状态；实际是否联网以对话页开关为准。")
        if st.button("保存开关", width="stretch"):
            cfg.ingest["ocr_enabled"] = ocr
            cfg.web_search["enabled"] = web
            _save_settings(cfg)
            st.success("已保存。")


def _save_settings(cfg: Config) -> None:
    import yaml

    with open(cfg.root / "settings.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg.raw, f, allow_unicode=True, sort_keys=False)


# 统计
def page_stats() -> None:
    st.title("📊 统计")
    svc = get_services()
    stats = _cached_stats()
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("文档总数", sum(stats["files"].values()))
    c2.metric("向量块", svc.indexer.count())
    c3.metric("已索引", stats["files"].get("indexed", 0))
    c4.metric("失败", stats["files"].get("failed", 0) + stats["files"].get("embedding_failed", 0))

    st.subheader("文件状态分布")
    st.bar_chart(stats["files"])

    st.subheader("最近 100 次回答延迟（p50 / p95）")
    lat = sorted(svc.db.recent_latencies(100))
    if lat:
        n = len(lat)
        p50 = int(round(statistics.median(lat)))
        # 小样本安全：索引不超过 n-1（原来 n=2 时 p95 会取到第 1 个元素）
        p95 = lat[min(n - 1, math.ceil(0.95 * n) - 1)]
        a, b, c = st.columns(3)
        a.metric("样本数", n)
        b.metric("p50 (ms)", p50)
        c.metric("p95 (ms)", p95)
    else:
        st.info("暂无回答数据。")


# ============================================================ 导航
def main() -> None:
    nav = st.navigation(
        {
            "主功能": [
                st.Page(page_import, title="导入"),
                st.Page(page_chat, title="对话"),
                st.Page(page_library, title="知识库"),
            ],
            "系统": [
                st.Page(page_settings, title="设置"),
                st.Page(page_stats, title="统计"),
            ],
        }
    )
    nav.run()


if __name__ == "__main__":
    main()
