"""全局配置：读取 .env + settings.yaml，支持 $VAR 环境变量插值。

设计要点：
- **有兜底**：settings.yaml 缺失或缺少 `paths` 段时，全部路径项退化为内置默认值（见
  ``DEFAULT_PATHS``），并给出明确中文告警；错误的配置**值**则抛出带「配置段.键 = 值」的
  清晰异常，绝不半途静默失败。
- **可重载**：``Config.reload()`` 重读 .env 与 settings.yaml 并原地刷新配置段字典；
  ``get_config(force_reload=True)`` 用于失效进程级缓存（``reload_providers()`` 等场景）。
- **不自动重载**：外部模块直接改 ``cfg.xxx["yyy"]``（如设置页保存阈值）会在下一次显式
  reload 时被文件内容覆盖，这是预期语义。
"""
from __future__ import annotations

import logging
import os
import re
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent

log = logging.getLogger(__name__)

# settings.yaml 中 paths 段的键名（缺失时用于报错提示与默认值兜底）
PATH_KEYS: tuple[str, ...] = (
    "storage_dir",
    "raw_dir",
    "chroma_dir",
    "db_path",
    "logs_dir",
    "userdict",
    "notes_dir",
)

# 路径项默认值：与 settings.yaml 当前值一致，保证删掉/缺项也能正常起应用
DEFAULT_PATHS: dict[str, str] = {
    "storage_dir": "storage",
    "raw_dir": "storage/raw",
    "chroma_dir": "storage/chroma_db",
    "db_path": "data/yannick_vault.db",
    "logs_dir": "logs",
    "userdict": "userdict.txt",
    "notes_dir": "storage/notes",
}

# 内联配置项的类型/取值规范：段名 -> {键名: (类型, 最小值, 最大值)}
# 只约束 settings.yaml 里已有、且下游会直接参与数值运算的标量项；未知键一律原样保留，
# 以免破坏其它模块自定义的配置键。
_INT = int
_FLOAT = float
_STR = str
_LIST = list
_BOOL = bool

_CONFIG_SPECS: dict[str, dict[str, tuple[type, float | None, float | None]]] = {
    "embedding": {
        "batch_size": (_INT, 1, 4096),
        "dim": (_INT, 1, 65536),
        "retries": (_INT, 0, 100),
        "normalize": (_BOOL, None, None),
    },
    "rerank": {
        "top_k": (_INT, 1, 1000),
    },
    "llm": {
        "stream": (_BOOL, None, None),
        "temperature": (_FLOAT, 0.0, 2.0),
        "max_tokens": (_INT, 1, 1_000_000),
    },
    "retrieval": {
        "dense_top_k": (_INT, 1, 10_000),
        "sparse_top_k": (_INT, 1, 10_000),
        "rrf_k": (_INT, 1, 10_000),
        "rrf_top_k": (_INT, 1, 10_000),
        "final_top_k": (_INT, 1, 10_000),
        "use_rerank": (_BOOL, None, None),
        "query_rewrite_threshold": (_FLOAT, None, None),
        "query_rewrite_variants": (_INT, 1, 100),
    },
    "refusal": {
        "absolute_threshold": (_FLOAT, None, None),
        "margin": (_FLOAT, None, None),
    },
    "splitter": {
        "chunk_size": (_INT, 1, 1_000_000),
        "overlap": (_INT, 0, 1_000_000),
        "min_chunk_size": (_INT, 0, 1_000_000),
        "max_parent_tokens": (_INT, 1, 1_000_000),
    },
    "ingest": {
        "workers": (_INT, 1, 256),
        "allowed_exts": (_LIST, None, None),
        "ocr_enabled": (_BOOL, None, None),
    },
    "chat": {
        "history_turns": (_INT, 0, 10_000),
        "max_context_chars": (_INT, 1, 10_000_000),
    },
    "watch": {
        "enabled": (_BOOL, None, None),
        "directory": (_STR, None, None),
        "interval_sec": (_FLOAT, 0.0, None),
    },
    "web_search": {
        "enabled": (_BOOL, None, None),
    },
    "agent": {
        "enabled": (_BOOL, None, None),
        "max_rounds": (_INT, 1, 100),
        "router": (_BOOL, None, None),
        "clarify": (_BOOL, None, None),
        "temperature": (_FLOAT, 0.0, 2.0),
        "max_tokens": (_INT, 1, 1_000_000),
    },
}

# 配置段名 -> Config 实例属性名（`_refresh` 原地更新这些字典，保持对象身份稳定）
SECTIONS: tuple[str, ...] = tuple(_CONFIG_SPECS)

_TRUE_WORDS = {"true", "yes", "y", "on", "1", "是"}
_FALSE_WORDS = {"false", "no", "n", "off", "0", "否"}


def _fmt(value: Any) -> str:
    """把配置值渲染成便于排错的文本（保留引号，能一眼看出字符串/数字差异）。"""
    return "'" + re.sub(r"\s+", " ", str(value)).strip() + "'"


class Config:
    """集中配置对象，持有所有可调参数。单例使用。"""

    def __init__(self, root: Path = ROOT, settings_file: str = "settings.yaml") -> None:
        load_dotenv(root / ".env", override=False)
        self.root = root
        self.settings_path = root / settings_file
        # 已告警过的未定义环境变量，避免刷屏
        self._warned_vars: set[str] = set()
        # 读取时已告警/异常集中的问题，reload 时清空重算
        self.warnings: list[str] = []
        self._loaded_stamp: tuple = ()
        self._refresh()

    # ---------- 加载与校验 ----------
    def _refresh(self) -> None:
        """（重新）读取 settings.yaml 并刷新全部配置属性；供 __init__ 与 reload() 复用。"""
        self.warnings = []
        self.raw = self._load_settings(self.settings_path)
        if not isinstance(self.raw, dict):
            self.raw = {}
        self._paths = self._load_paths()
        self._load_sections()
        self.schema_version = 2
        self._loaded_stamp = self._stamp()

    def _load_settings(self, path: Path) -> dict[str, Any]:
        if not path.exists():
            self._warn(
                f"未找到配置文件 {path}，全部配置将使用内置默认值；"
                f"若刚修改过文件名请确认路径是否正确。"
            )
            return {}
        with open(path, encoding="utf-8") as f:
            data = yaml.safe_load(f)
        if data is None:
            return {}
        if not isinstance(data, dict):
            raise ValueError(
                f"配置文件 {path} 的顶层结构必须是「键: 值」映射，实际读到 {type(data).__name__}。"
            )
        return data

    def _load_paths(self) -> dict[str, str]:
        """合并默认路径与 settings.yaml 的 paths 段，逐项做插值。"""
        raw_paths = self.raw.get("paths") or {}
        if not isinstance(raw_paths, dict):
            raise ValueError(
                f"配置项 paths 必须是「键: 值」映射（配置文件：{self.settings_path}），"
                f"实际为 {type(raw_paths).__name__}（{_fmt(raw_paths)}）。"
            )
        if "paths" not in self.raw:
            self._warn(
                f"配置文件 {self.settings_path} 缺少 paths 段，已使用内置默认路径"
                f"（如 db_path={DEFAULT_PATHS['db_path']}）。"
            )

        paths: dict[str, str] = dict(DEFAULT_PATHS)
        for key, value in raw_paths.items():
            if value is None or value == "":
                if key in DEFAULT_PATHS:
                    self._warn(
                        f"配置项 paths.{key} 为空，已回退默认值 '{DEFAULT_PATHS[key]}'"
                        f"（配置文件：{self.settings_path}）。"
                    )
                else:
                    self._warn(
                        f"配置项 paths.{key} 为空，已忽略（配置文件：{self.settings_path}）。"
                    )
                continue
            paths[key] = self._interp(str(value))
        return paths

    def _load_sections(self) -> None:
        """按 _CONFIG_SPECS 校验数值/布尔/列表项，并原地刷新配置段字典。"""
        for name in SECTIONS:
            section = self.raw.get(name)
            if section is None:
                section = {}
            if not isinstance(section, dict):
                raise ValueError(
                    f"配置段 {name} 必须是「键: 值」映射（配置文件：{self.settings_path}），"
                    f"实际为 {type(section).__name__}（{_fmt(section)}）。"
                )
            section = self._coerce_section(name, section)
            current = getattr(self, name, None)
            if isinstance(current, dict):
                # 原地更新：保持 dict 对象身份，外部持有的引用不会失效
                current.clear()
                current.update(section)
            else:
                setattr(self, name, section)

    def _coerce_section(self, name: str, section: dict[str, Any]) -> dict[str, Any]:
        specs = _CONFIG_SPECS.get(name, {})
        out: dict[str, Any] = {}
        for key, value in section.items():
            spec = specs.get(key)
            out[key] = value if spec is None else self._coerce(name, key, value, spec)
        return out

    def _coerce(
        self, section: str, key: str, value: Any, spec: tuple[type, float | None, float | None]
    ) -> Any:
        """把配置值转成期望类型；无法转换或超出范围时抛出带定位信息的异常。"""
        kind, lo, hi = spec
        label = f"{section}.{key}"
        if isinstance(value, bool) and kind is not _BOOL:
            raise self._bad_type(label, value, kind)
        if kind is _BOOL:
            if isinstance(value, bool):
                return value
            if isinstance(value, (int, float)) and value in (0, 1):
                return bool(value)
            if isinstance(value, str):
                text = value.strip().lower()
                if text in _TRUE_WORDS:
                    return True
                if text in _FALSE_WORDS:
                    return False
            raise self._bad_type(label, value, kind)

        if kind is _LIST:
            if isinstance(value, (list, tuple)):
                return list(value)
            raise self._bad_type(label, value, kind)

        if kind is _STR:
            if isinstance(value, str):
                return value
            raise self._bad_type(label, value, kind)

        try:
            if kind is _INT:
                if isinstance(value, float) and not value.is_integer():
                    raise ValueError(value)
                num = int(value)
            else:  # _FLOAT
                num = float(value)
        except (TypeError, ValueError):
            raise self._bad_type(label, value, kind) from None

        if lo is not None and num < lo:
            raise self._bad_range(label, value, f"不能小于 {lo}")
        if hi is not None and num > hi:
            raise self._bad_range(label, value, f"不能大于 {hi}")
        return num

    def _bad_type(self, label: str, value: Any, kind: type) -> ValueError:
        want = "整数" if kind is _INT else "数字" if kind is _FLOAT else (
            "布尔值 true/false" if kind is _BOOL else "列表" if kind is _LIST else "文本"
        )
        return ValueError(
            f"配置项 {label} = {_fmt(value)} 的类型不合法：需要{want}"
            f"（配置文件：{self.settings_path}）。"
            f"请去掉多余的引号或改正类型，例如 {label}: {_example_for(kind)}。"
        )

    def _bad_range(self, label: str, value: Any, reason: str) -> ValueError:
        return ValueError(
            f"配置项 {label} = {_fmt(value)} 的取值不合法：{reason}"
            f"（配置文件：{self.settings_path}）。"
        )

    def _warn(self, message: str) -> None:
        """记录配置告警：既写日志（控制台可见），也存入 self.warnings 便于程序自检。"""
        self.warnings.append(message)
        log.warning("配置告警：%s", message)

    # ---------- 环境变量插值 ----------
    def _interp(self, s: str) -> str:
        """展开 ``$VAR``：未定义的环境变量保留原样并告警，绝不静默替换成空串。

        需要字面量 ``$`` 时写 ``$$``（会渲染成单个 ``$``）。变量值本身是路径，不做去引号处理。
        """

        def repl(m: re.Match[str]) -> str:
            if m.group(0) == "$$":
                return "$"
            name = m.group(1)
            if name in os.environ:
                return os.environ[name]
            if name not in self._warned_vars:
                self._warned_vars.add(name)
                self._warn(
                    f"环境变量 ${name} 未定义，插值已保留原样 '${name}'"
                    f"（来源：{self.settings_path}）。"
                    f"请在 .env 或系统环境中定义 ${name}，否则该配置项不会生效"
                    f"（例如 $DATA_DIR/vault.db 会解析成错误的路径）。"
                )
            return m.group(0)

        return re.sub(r"\$\$|\$(\w+)", repl, s)

    # ---------- 路径 ----------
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
        if key not in self._paths:
            known = "、".join(PATH_KEYS)
            raise KeyError(
                f"未知路径配置项 paths.{key}（配置文件：{self.settings_path}）。"
                f"可用键：{known}。"
            )
        p = Path(self._paths[key])
        return p if p.is_absolute() else self.root / p

    def ensure_dirs(self) -> None:
        for p in (self.raw_dir, self.chroma_dir, self.db_path.parent, self.logs_dir):
            p.mkdir(parents=True, exist_ok=True)

    # ---------- 重载 ----------
    def reload(self) -> "Config":
        """重读 .env 与 settings.yaml，并原地刷新自身配置（返回 self，便于链式调用）。

        注意：其它模块对 ``cfg.xxx["yyy"]`` 的运行时修改（如设置页保存阈值）会被文件内容
        覆盖，这是预期语义；本方法不会自动触发，需要调用方显式调用。
        """
        load_dotenv(self.root / ".env", override=False)
        self._refresh()
        log.info("配置已重载：%s", self.settings_path)
        return self

    def is_stale(self) -> bool:
        """settings.yaml 或 .env 自上次加载后是否被改动过。"""
        return self._stamp() != self._loaded_stamp

    def _stamp(self) -> tuple:
        out = []
        for p in (self.settings_path, self.root / ".env"):
            try:
                st = p.stat()
                out.append((str(p), st.st_mtime_ns, st.st_size))
            except OSError:
                out.append((str(p), None, None))
        return tuple(out)

    def __repr__(self) -> str:
        return f"Config(root={self.root!r}, settings={self.settings_path.name!r})"


def _example_for(kind: type) -> str:
    return {
        _INT: "800",
        _FLOAT: "0.62",
        _BOOL: "true",
        _LIST: "['.pdf', '.md']",
        _STR: "'storage/notes'",
    }.get(kind, "值")


def get_config(force_reload: bool = False, root: Path = ROOT) -> Config:
    """进程级缓存，避免每次重复读文件。

    ``force_reload=True`` 时丢弃缓存重新构造 Config（并重建目录），
    供「重载配置 / 重载服务」这类显式刷新场景使用；无参调用的行为保持不变。
    ``root`` 仅用于测试或脚本指定项目根目录，默认与模块级 ``ROOT`` 一致。
    """
    root = Path(root)
    if force_reload:
        get_config._cache = None
    elif (
        get_config._cache is not None
        # _root 未记录时不能判定"换了根目录"，否则外部（脚本/测试）直接给
        # _cache 赋过值的场景会被误清缓存，导致配置静默回落成真实 settings.yaml
        and get_config._root is not None
        and get_config._root != root
    ):
        # 不同根目录的配置不能共用同一份缓存
        get_config._cache = None
    if get_config._cache is None:
        get_config._cache = Config(root=root)
        get_config._cache.ensure_dirs()
    get_config._root = root
    return get_config._cache


get_config._cache: Config | None = None
get_config._root: Path | None = None
