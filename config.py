"""全局配置：读取 .env + settings.yaml，支持 $VAR 环境变量插值。"""
from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent


class Config:
    """集中配置对象，持有所有可调参数。单例使用。"""

    def __init__(self, root: Path = ROOT, settings_file: str = "settings.yaml") -> None:
        load_dotenv(root / ".env", override=False)
        self.root = root
        self.raw = self._load_settings(root / settings_file)
        self._paths = {k: self._interp(str(v)) for k, v in self.raw["paths"].items()}
        self.embedding = self.raw.get("embedding", {})
        self.rerank = self.raw.get("rerank", {})
        self.llm = self.raw.get("llm", {})
        self.retrieval = self.raw.get("retrieval", {})
        self.refusal = self.raw.get("refusal", {})
        self.splitter = self.raw.get("splitter", {})
        self.ingest = self.raw.get("ingest", {})
        self.chat = self.raw.get("chat", {})
        self.watch = self.raw.get("watch", {})
        self.web_search = self.raw.get("web_search", {})
        self.agent = self.raw.get("agent", {})
        self.schema_version = 2

    # ---------- 路径 ----------
    def _load_settings(self, path: Path) -> dict[str, Any]:
        if path.exists():
            with open(path, encoding="utf-8") as f:
                data = yaml.safe_load(f) or {}
        else:
            data = {}
        return data

    def _interp(self, s: str) -> str:
        return re.sub(r"\$(\w+)", lambda m: os.environ.get(m.group(1), ""), s)

    @property
    def raw_dir(self) -> Path:
        return self._resolve("raw_dir")

    @property
    def chroma_dir(self) -> Path:
        return self._resolve("chroma_dir")

    @property
    def db_path(self) -> Path:
        return self._resolve("db_path")

    @property
    def logs_dir(self) -> Path:
        return self._resolve("logs_dir")

    @property
    def storage_dir(self) -> Path:
        return self._resolve("storage_dir")

    @property
    def userdict_path(self) -> Path:
        return self._resolve("userdict")

    @property
    def notes_dir(self) -> Path:
        return self._resolve("notes_dir")

    def _resolve(self, key: str) -> Path:
        p = Path(self._paths[key])
        return p if p.is_absolute() else self.root / p

    def ensure_dirs(self) -> None:
        for p in (self.raw_dir, self.chroma_dir, self.db_path.parent, self.logs_dir):
            p.mkdir(parents=True, exist_ok=True)


def get_config() -> Config:
    """进程级缓存，避免每次重复读文件。"""
    if get_config._cache is None:
        get_config._cache = Config()
        get_config._cache.ensure_dirs()
    return get_config._cache


get_config._cache: Config | None = None
