"""多轮会话与上下文管理：会话 CRUD + 历史窗口（引用压缩/滑动截断）。"""
from __future__ import annotations

from core import db as db_mod
from core.db import Database
from core.logging_setup import get_logger

log = get_logger("chat")


class ChatManager:
    def __init__(self, cfg, database: Database) -> None:
        self.cfg = cfg
        self.db = database

    # ---------- 会话 ----------
    def create(self, title: str = "新对话") -> int:
        return self.db.create_session(title)

    def rename(self, session_id: int, title: str) -> None:
        self.db.rename_session(session_id, title)

    def delete(self, session_id: int) -> None:
        self.db.delete_session(session_id)

    def list_sessions(self) -> list[dict]:
        return self.db.list_sessions()

    def get_history(self, session_id: int) -> list[dict]:
        return self.db.get_messages(session_id)

    # ---------- 历史构建 ----------
    def build_llm_history(self, session_id: int) -> list[dict]:
        """取最近 N 轮，按 token 预算滑动截断。"""
        turns = self.cfg.chat.get("history_turns", 8)
        max_chars = self.cfg.chat.get("max_context_chars", 60000) // 2
        msgs = self.db.last_messages(session_id, n=turns * 2)
        history: list[dict] = []
        total = 0
        for m in reversed(msgs):
            content = m.get("content") or ""
            # 超预算时整条跳过更早的消息，而不是截断成残缺片段
            if total + len(content) > max_chars:
                continue
            history.append({"role": "assistant" if m["role"] == "assistant" else "user", "content": content})
            total += len(content)
        return list(reversed(history))

    def save_user(self, session_id: int, content: str) -> None:
        self.db.add_message(session_id, "user", content)
        self.db.touch_session(session_id)

    def save_assistant(
        self,
        session_id: int,
        content: str,
        citations: list[dict] | None = None,
        trace_id: str | None = None,
        latency_ms: int | None = None,
        meta: dict | None = None,
    ) -> None:
        self.db.add_message(session_id, "assistant", content, citations, trace_id, latency_ms, meta)
        self.db.touch_session(session_id)
