"""服务装配：从 Config 构建全部组件，进程内复用。"""
from __future__ import annotations

from config import Config, get_config
from core import db as db_mod
from core.agent import Agent
from core.chat import ChatManager
from core.indexer import Indexer
from core.ingest import IngestEngine
from core.logging_setup import get_logger, setup_logging
from core.qa_engine import QAEngine
from core.retriever import Retriever
from providers import base as pb

log = get_logger("services")


class Services:
    """持有所有运行时组件，惰性初始化 + 缓存。"""

    def __init__(self, cfg: Config | None = None) -> None:
        self.cfg = cfg or get_config()
        setup_logging(self.cfg.logs_dir)
        self._db: db_mod.Database | None = None
        self._indexer: Indexer | None = None
        self._embedder = None
        self._reranker = None
        self._llm = None
        self._retriever: Retriever | None = None
        self._qa: QAEngine | None = None
        self._chat: ChatManager | None = None
        self._agent: Agent | None = None
        self._ingest: IngestEngine | None = None
        self._dim_warned = False

    @property
    def db(self) -> db_mod.Database:
        if self._db is None:
            self._db = db_mod.Database(self.cfg.db_path)
            self._init_meta()
        return self._db

    def _init_meta(self) -> None:
        self._db.set_meta("schema_version", self.cfg.schema_version)

    @property
    def embedder(self):
        if self._embedder is None:
            name = self.cfg.embedding.get("provider", "siliconflow")
            self._embedder = pb.build_embedding(
                name,
                dim=self.cfg.embedding.get("dim", 1024),
                batch_size=self.cfg.embedding.get("batch_size", 64),
            )
            self._check_dim()
            log.info("embedding_ready", provider=self._embedder.name, dim=self._embedder.dim)
        return self._embedder

    def _check_dim(self) -> None:
        """更换 embedding 模型（维度变化）时提示重建索引。"""
        if self._indexer is not None:
            return
        stored_dim = self.db.get_meta("embedding_dim")
        if stored_dim and int(stored_dim) != int(self.cfg.embedding.get("dim", 0)) and not self._dim_warned:
            self._dim_warned = True
            log.warning(
                "embedding_dim_changed",
                stored=stored_dim,
                current=self.cfg.embedding.get("dim", 0),
                hint="运行 scripts/rebuild_index.py 重建索引",
            )

    @property
    def indexer(self) -> Indexer:
        if self._indexer is None:
            self._indexer = Indexer(
                self.cfg.chroma_dir,
                dim=self.cfg.embedding.get("dim", 1024),
                schema_version=self.cfg.schema_version,
            )
        return self._indexer

    @property
    def reranker(self):
        if self._reranker is None:
            name = self.cfg.rerank.get("provider", "none")
            self._reranker = pb.build_reranker(name, **self.cfg.rerank)
        return self._reranker

    @property
    def llm(self):
        if self._llm is None:
            name = self.cfg.llm.get("provider", "api")
            self._llm = pb.build_llm(name, **self.cfg.llm)
        return self._llm

    @property
    def retriever(self) -> Retriever:
        if self._retriever is None:
            self._retriever = Retriever(self.cfg, self.db, self.indexer, self.embedder, self.reranker)
        return self._retriever

    @property
    def qa(self) -> QAEngine:
        if self._qa is None:
            self._qa = QAEngine(self.cfg, self.db, self.retriever, self.llm)
        return self._qa

    @property
    def chat(self) -> ChatManager:
        if self._chat is None:
            self._chat = ChatManager(self.cfg, self.db)
        return self._chat

    @property
    def agent(self) -> Agent:
        if self._agent is None:
            self._agent = Agent(
                self.cfg, self.db, self.chat, self.qa,
                retriever=self.retriever, indexer=self.indexer, ingest=self.ingest,
            )
        return self._agent

    @property
    def ingest(self) -> IngestEngine:
        if self._ingest is None:
            self._ingest = IngestEngine(self.cfg, self.db, self.indexer, self.embedder)
        return self._ingest

    def reload_providers(self) -> None:
        """设置页修改后重载配置与 Provider（保留 db / indexer）。"""
        self.cfg = get_config()
        for attr in ("_embedder", "_reranker", "_llm", "_retriever", "_qa", "_ingest", "_agent"):
            setattr(self, attr, None)
        self._dim_warned = False
        log.info("services_reloaded")
