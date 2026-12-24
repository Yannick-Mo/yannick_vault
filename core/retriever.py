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
        """把 filters 的 doc_ids / file_name(s) 解析为允许的 doc_id 集合。None 表示不过滤。

        文件名匹配顺序：源名 → 文件名（含扩展名）→ 文件名去扩展名 → 子串。
        关键：dense 与 sparse 两侧必须用**同一个**集合判定，否则会出现
        "语义通道按精确名过滤、关键词通道按模糊名过滤"的不对称召回。
        """
        if not filters:
            return None
        explicit = False
        ids: set[int] = set()
        if filters.get("doc_ids"):
            explicit = True
            ids |= {int(d) for d in filters["doc_ids"]}
        names = []
        if filters.get("file_name"):
            names.append(filters["file_name"])
        if filters.get("file_names"):
            names.extend(filters["file_names"])
        names = [str(n).strip().lower() for n in names if n and str(n).strip()]
        if names:
            explicit = True
            for f in self.db.list_files(limit=100000):
                full = ((getattr(f, "source_name", None) or f.name) or "").lower()
                cand_stem = Path(full).stem
                for n in names:
                    if n == full or n == cand_stem or (len(n) >= 2 and n in full):
                        ids.add(f.id)
                        break
        return ids if explicit else None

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
        allowed_doc_ids = self._resolve_allowed_doc_ids(filters)
        if allowed_doc_ids is not None and not allowed_doc_ids:
            return []  # 指定了 doc_ids/file_names 但无匹配文档
        indexed_doc_ids = self.db.indexed_doc_ids()
        if not indexed_doc_ids:
            return []
        # 有明确筛选时按解析出的 doc_id 集合下推（与 sparse 端用同一集合，
        # 否则"按精确文件名过滤语义通道、按模糊名过滤关键词通道"会不对称，
        # 用户传不带扩展名的名字时语义通道会整个失明）；集合过大则改为后过滤。
        if allowed_doc_ids is not None and len(allowed_doc_ids) <= 200:
            where = {"doc_id": {"$in": sorted(allowed_doc_ids)}}
        elif filters:
            where = self._metadata_where(filters)
        else:
            where = None

        # 1) 语义 Top-K（score 即余弦相似度）
        emb = self.embedder.embed([query])[0]
        dense_raw = self.indexer.query(emb, n_results=r.get("dense_top_k", 20), where=where)
        dense = [(d["chunk_id"], d["score"]) for d in dense_raw]
        cosine_map = {d["chunk_id"]: d["score"] for d in dense_raw}

        # 2) 关键词 Top-K（BM25 不支持下推 where，按允许 doc_id 后过滤）
        sparse = self.sparse.search(query, k=r.get("sparse_top_k", 20))
        if allowed_doc_ids is not None:
            sparse = [
                x for x in sparse
                if (c := self.db.get_chunk(x[0])) is not None and c.doc_id in allowed_doc_ids
            ]

        # 3) RRF 融合后按文档状态过滤：状态不是 indexed 的文档（失败/重复/重导中途）
        #    即使残留向量也不得进入结果，否则会把失效内容当成依据引用出去
        fused = rrf_fuse(dense, sparse, k=r.get("rrf_k", 60))[: r.get("rrf_top_k", 15)]
        chunk_map = {cid: self.db.get_chunk(cid) for cid, _ in fused}
        fused = [
            (cid, s)
            for cid, s in fused
            if (c := chunk_map.get(cid)) is not None
            and c.doc_id in indexed_doc_ids
            and (allowed_doc_ids is None or c.doc_id in allowed_doc_ids)
        ]
        if not fused:
            return []

        # 4) 重排
        conf_reranker = (
            use_rerank
            and getattr(self.reranker, "confidence_scores", False)
        )
        if use_rerank and fused:
            pairs = [(chunk_map[cid].text if chunk_map.get(cid) else "", s) for cid, s in fused]
            reranked = self.reranker.rerank(
                query, pairs, top_k=min(top_k, len(fused))
            )
            chosen = [(fused[i][0], fused[i][1], rs) for i, rs in reranked]
        else:
            chosen = [(cid, s, s) for cid, s in fused[:top_k]]

        # 只被 BM25 命中的候选在 dense 结果里没有分数，补算真实余弦，
        # 否则会被记为 0.0 并被拒答护栏误判成"没找到相关内容"
        if not conf_reranker:
            missing = [cid for cid, _s, _f in chosen if cid not in cosine_map]
            if missing:
                cosine_map.update(self.indexer.similarities(emb, missing))

        # 5) 父子块展开
        hits: list[Hit] = []
        for cid, rrf_score, final_score in chosen:
            leaf = chunk_map.get(cid) or self.db.get_chunk(cid)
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
        # 统一按置信度降序（BM25 单独命中的块可能插到前面，排序后交给上层的 Top-N 才正确）
        hits.sort(key=lambda h: h.cosine, reverse=True)
        return hits
