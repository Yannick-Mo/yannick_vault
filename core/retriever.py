"""混合检索：语义(向量) + 关键词(BM25) → RRF 融合 → 重排 → 父子块展开。"""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import jieba

from core import db as db_mod
from core.db import Chunk
from core.logging_setup import get_logger
from core.splitter import estimate_tokens

log = get_logger("retriever")

_STOP = set(
    "的 了 和 是 在 我 有 就 不 人 都 一 一个 上 也 很 到 说 要 去 你 会 着 没有 看 好 "
    "the a an is are was were to of and in on for with it this that at by from".split()
)


def _tokenize(text: str) -> list[str]:
    return [w for w in jieba.lcut(text) if w.strip() and not _is_punct(w)]


def _is_punct(w: str) -> bool:
    return bool(re.fullmatch(r"[\s\W_]+", w, flags=re.UNICODE))


class SparseIndex:
    """BM25 稀疏索引，懒构建 + 增量追加。"""

    def __init__(self, database: db_mod.Database) -> None:
        self.db = database
        self._bm25 = None
        self._chunk_ids: list[int] = []
        self._known_count: int | None = None
        self._load_userdict()

    def _load_userdict(self) -> None:
        try:
            ud = Path(self.db.db_path).parent.parent / "userdict.txt"
            if ud.exists():
                jieba.load_userdict(str(ud))
        except Exception:  # pragma: no cover
            pass

    def _ensure(self) -> None:
        count = self.db.count_indexed_chunks()
        if self._bm25 is None or count != self._known_count:
            self.rebuild()

    def rebuild(self) -> None:
        from rank_bm25 import BM25Okapi

        chunks = self.db.all_chunks_for_bm25()
        self._chunk_ids = [c.id for c in chunks]
        corpus = [_tokenize(c.text) for c in chunks]
        self._bm25 = BM25Okapi(corpus) if corpus else None
        self._known_count = len(chunks)
        log.info("bm25_built", chunks=len(chunks))

    def search(self, query: str, k: int = 20) -> list[tuple[int, float]]:
        self._ensure()
        if self._bm25 is None:
            return []
        tokens = _tokenize(query)
        if not tokens:
            return []
        scores = self._bm25.get_scores(tokens)
        ranked = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
        return [(self._chunk_ids[i], float(scores[i])) for i in ranked[:k] if scores[i] > 0]


@dataclass
class Hit:
    chunk_id: int
    doc_id: int
    file_name: str
    page: int | None
    chunk_index: int
    score: float  # 排序分：重排分；未重排/Noop 重排时为 RRF 分
    leaf: Chunk
    parent: Chunk | None
    cosine: float = 0.0  # 置信度：真实重排返回置信度分数时取重排分，否则 dense 余弦相似度


def rrf_fuse(
    dense: list[tuple[int, float]], sparse: list[tuple[int, float]], k: int = 60
) -> list[tuple[int, float]]:
    """Reciprocal Rank Fusion。输入为 (chunk_id, score) 有序列表。"""
    scores: dict[int, float] = {}
    for i, (cid, _) in enumerate(dense):
        scores[cid] = scores.get(cid, 0.0) + 1.0 / (k + i + 1)
    for i, (cid, _) in enumerate(sparse):
        scores[cid] = scores.get(cid, 0.0) + 1.0 / (k + i + 1)
    return sorted(scores.items(), key=lambda x: x[1], reverse=True)


class Retriever:
    def __init__(self, cfg, database: db_mod.Database, indexer, embedder, reranker) -> None:
        self.cfg = cfg
        self.db = database
        self.indexer = indexer
        self.embedder = embedder
        self.reranker = reranker
        self.sparse = SparseIndex(database)

    def _metadata_where(self, filters: dict | None) -> dict | None:
        """把高层过滤器转成 ChromaDB where。支持 file_name / file_names / doc_ids。"""
        if not filters:
            return None
        clauses = []
        if filters.get("file_name"):
            clauses.append({"file_name": {"$eq": filters["file_name"]}})
        if filters.get("file_names"):
            clauses.append({"file_name": {"$in": list(filters["file_names"])}})
        if filters.get("doc_ids"):
            clauses.append({"doc_id": {"$in": [int(d) for d in filters["doc_ids"]]}})
        if len(clauses) == 0:
            return None
        if len(clauses) == 1:
            return clauses[0]
        return {"$and": clauses}

    def _resolve_allowed_doc_ids(self, filters: dict | None) -> set[int] | None:
        """把 filters 的 doc_ids / file_names 解析为稀疏端允许的 doc_id 集合。None 表示不过滤。

        文件名匹配顺序：源名 → 文件名（含扩展名）→ 文件名去扩展名 → 含扩展名文件名子串。
        """
        if not filters:
            return None
        if filters.get("doc_ids"):
            return {int(d) for d in filters["doc_ids"]}
        if filters.get("file_names"):
            names = [n.lower().strip() for n in filters["file_names"] if n and str(n).strip()]
            ids: set[int] = set()
            for f in self.db.list_files(limit=100000):
                full = (getattr(f, "source_name", None) or f.name) or f.name
                cand = full.lower()
                cand_stem = Path(cand).stem
                for n in names:
                    if (
                        n == cand
                        or n == cand_stem
                        or (n.endswith(Path(f.name).suffix.lower()) and n in cand)
                        or (len(n) >= 2 and n in cand_stem)
                    ):
                        ids.add(f.id)
                        break
            return ids
        return None

    def hybrid_search(
        self,
        query: str,
        top_k: int | None = None,
        filters: dict | None = None,
        use_rerank: bool | None = None,
    ) -> list[Hit]:
        r = self.cfg.retrieval
        top_k = top_k or r.get("final_top_k", 5)
        use_rerank = r.get("use_rerank", True) if use_rerank is None else use_rerank
        where = self._metadata_where(filters)

        # 1) 语义 Top-K（score 即余弦相似度）
        emb = self.embedder.embed([query])[0]
        dense_raw = self.indexer.query(emb, n_results=r.get("dense_top_k", 20), where=where)
        dense = [(d["chunk_id"], d["score"]) for d in dense_raw]
        cosine_map = {d["chunk_id"]: d["score"] for d in dense_raw}

        # 2) 关键词 Top-K（BM25 不支持下推 where，按允许 doc_id 后过滤）
        sparse = self.sparse.search(query, k=r.get("sparse_top_k", 20))
        allowed_doc_ids = self._resolve_allowed_doc_ids(filters)
        if allowed_doc_ids is not None:
            if not allowed_doc_ids:
                return []  # 指定了 doc_ids/file_names 但无匹配文档
            sparse = [
                x for x in sparse
                if (c := self.db.get_chunk(x[0])) is not None and c.doc_id in allowed_doc_ids
            ]

        # 3) RRF 融合取 Top-15
        fused = rrf_fuse(dense, sparse, k=r.get("rrf_k", 60))[: r.get("rrf_top_k", 15)]
        # 4) 重排
        conf_reranker = (
            use_rerank
            and getattr(self.reranker, "confidence_scores", False)
        )
        if use_rerank and fused:
            fetched = {}
            for cid, _s in fused:
                fetched[cid] = self.db.get_chunk(cid)
            pairs = [(fetched[cid].text if fetched[cid] else "", s) for cid, s in fused]
            reranked = self.reranker.rerank(
                query, pairs, top_k=min(top_k, len(fused))
            )
            chosen = [(fused[i][0], fused[i][1], rs) for i, rs in reranked]
        else:
            chosen = [(cid, s, s) for cid, s in fused[:top_k]]

        # 5) 父子块展开
        hits: list[Hit] = []
        for cid, rrf_score, final_score in chosen:
            leaf = self.db.get_chunk(cid)
            if not leaf:
                continue
            file = self.db.get_file(leaf.doc_id)
            parent = self.db.get_parent_chunk(cid)
            hits.append(
                Hit(
                    chunk_id=cid,
                    doc_id=leaf.doc_id,
                    file_name=(getattr(file, "source_name", None) or file.name) if file else str(leaf.doc_id),
                    page=leaf.page,
                    chunk_index=leaf.index,
                    score=final_score,
                    leaf=leaf,
                    parent=parent,
                    cosine=(final_score if conf_reranker else cosine_map.get(cid, 0.0)),
                )
            )
        return hits
