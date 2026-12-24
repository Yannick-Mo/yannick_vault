"""日志配置：structlog JSON 日志，支持 trace_id / request_id 上下文。"""
from __future__ import annotations

import contextvars
import logging
import sys
from logging.handlers import RotatingFileHandler
from pathlib import Path

import structlog

_trace_var: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "trace_id", default=None
)


def set_trace_id(trace_id: str) -> None:
    _trace_var.set(trace_id)


def get_trace_id() -> str | None:
    return _trace_var.get()


def add_trace_id(logger, method_name, event_dict):
    tid = _trace_var.get()
    if tid:
        event_dict["trace_id"] = tid
    return event_dict


def setup_logging(logs_dir: Path, level: int = logging.INFO) -> None:
    logs_dir.mkdir(parents=True, exist_ok=True)
    # 轮转日志：长时间运行（flask/streamlit/watch 共用一份日志）不至于把磁盘写满
    file_handler = RotatingFileHandler(
        logs_dir / "yannick_vault.log",
        maxBytes=10 * 1024 * 1024,
        backupCount=5,
        encoding="utf-8",
    )
    file_handler.setLevel(level)

    stream_handler = logging.StreamHandler(sys.stdout)
    stream_handler.setLevel(level)

    logging.basicConfig(
        level=level,
        format="%(message)s",
        handlers=[file_handler, stream_handler],
        force=True,
    )

    structlog.configure(
        processors=[
            add_trace_id,
            structlog.stdlib.filter_by_level,
            structlog.stdlib.add_logger_name,
            structlog.stdlib.add_log_level,
            structlog.stdlib.PositionalArgumentsFormatter(),
            structlog.processors.TimeStamper(fmt="iso", utc=False),
            structlog.processors.StackInfoRenderer(),
            structlog.processors.format_exc_info,
            structlog.processors.JSONRenderer(ensure_ascii=False),
        ],
        wrapper_class=structlog.stdlib.BoundLogger,
        logger_factory=structlog.stdlib.LoggerFactory(),
        cache_logger_on_first_use=True,
    )


def get_logger(name: str = "yannick_vault"):
    return structlog.get_logger(name)
