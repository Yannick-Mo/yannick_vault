"""ChromaDB 索引管理 —— 可重建的衍生索引（SSOT 在 SQLite）。"""
from __future__ import annotations

from pathlib import Path

from core.db import Chunk
from core.logging_setup import get_logger

log = get_logger("indexer")

COLLECTION = "yannick_vault"


class Indexer:
    def __init__(self, chroma_dir: Path, dim: int, schema_version: int) -> None:
        import chromadb

        self._client = chromadb.PersistentClient(path=str(chroma_dir))
        self._collection = self._client.get_or_create_collection(
            name=COLLECTION,
            metadata={"hnsw:space": "cosine", "schema_version": schema_version},
        )
        self.dim = dim
        self.schema_version = schema_version

    # ---------- 增删 ----------
    def add_chunks(
        self,
        doc_id: int,
        file_name: str,
        chunks: list[Chunk],
        embeddings: list[list[float]],
    ) -> None:
        if not chunks:
            return
        # 只有叶子块（parent_id 不为 None）参与检索。父块若一起入向量库，
        # 同一段内容会在候选池里重复占位，且命中父块时无法再向上展开。
        leaves = [c for c in chunks if c.parent_id is not None]
        if len(leaves) != len(chunks):
            log.warning("skipped_parent_chunks", doc_id=doc_id, skipped=len(chunks) - len(leaves))
            keep = {id(c) for c in leaves}
            embeddings = [e for c, e in zip(chunks, embeddings) if id(c) in keep]
            chunks = leaves
        if not chunks:
            return
        ids = [f"{doc_id}:{c.id}" for c in chunks]
        metas = [
            {
                "doc_id": doc_id,
                "chunk_id": c.id,
                "file_name": file_name,
                "chunk_index": c.index,
                "page": c.page,
            }
            for c in chunks
        ]
        docs = [c.text for c in chunks]
        self._collection.upsert(ids=ids, embeddings=embeddings, documents=docs, metadatas=metas)

    def delete_doc(self, doc_id: int) -> None:
        self._collection.delete(where={"doc_id": doc_id})

    def delete_chunk(self, chunk_id: int) -> None:
        """按 chunk_id 删除向量（chunk_id 在 DB 内全局唯一）。"""
        self._collection.delete(where={"chunk_id": chunk_id})

    def reset(self) -> None:
        self._client.delete_collection(COLLECTION)
        self._collection = self._client.get_or_create_collection(
            name=COLLECTION,
            metadata={"hnsw:space": "cosine", "schema_version": self.schema_version},
        )

    # ---------- 查询 ----------
    def query(
        self, embedding: list[float], n_results: int = 20, where: dict | None = None
    ) -> list[dict]:
        """返回 [{chunk_id, doc_id, file_name, page, chunk_index, score}]，score 为余弦相似度。"""
        if self._collection.count() == 0:
            return []
        kw = {}
        if where:
            kw["where"] = where
        resp = self._collection.query(
            query_embeddings=[embedding], n_results=n_results, include=["metadatas", "distances"], **kw
        )
        out = []
        metas = resp.get("metadatas") or [[]]
        dists = resp.get("distances") or [[]]
        for m, d in zip(metas[0], dists[0]):
            out.append(
                {
                    "chunk_id": m["chunk_id"],
                    "doc_id": m["doc_id"],
                    "file_name": m.get("file_name"),
                    "page": m.get("page"),
                    "chunk_index": m.get("chunk_index"),
                    "score": 1.0 - float(d),  # cosine distance -> similarity
                }
            )
        return out

    def count(self) -> int:
        return self._collection.count()

    def similarities(self, embedding: list[float], chunk_ids: list[int]) -> dict[int, float]:
        """为指定 chunk 计算真实余弦相似度（只用于"仅被 BM25 命中"的候选）。

        混合检索的置信度默认取 dense 端余弦；只被关键词命中的块在 dense 结果里
        没有分数，若一律记 0.0 会被拒答护栏判成"没找到"，造成误拒答。
        """
        if not chunk_ids:
            return {}
        try:
            got = self._collection.get(ids=[str(i) for i in chunk_ids], include=["embeddings"])
        except Exception as e:  # 向量库异常不应影响检索主流程
            log.warning("similarities_failed", error=str(e))
            return {}
        embs = got.get("embeddings")
        if embs is None:
            return {}
        if hasattr(embs, "tolist"):  # numpy 数组
            embs = embs.tolist()
        ids = got.get("ids") or []
        out: dict[int, float] = {}
        qn = _norm(embedding)
        if qn == 0.0:
            return {}
        for cid, vec in zip(ids, embs):
            if vec is None:
                continue
            vn = _norm(vec)
            if vn == 0.0:
                continue
            out[int(cid)] = sum(a * b for a, b in zip(embedding, vec)) / (qn * vn)
        return out


def _norm(vec) -> float:
    return float(sum(float(x) * float(x) for x in vec)) ** 0.5
