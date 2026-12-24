"""摄入管道：批量 / 增量 / MD5 去重 / 容错隔离 / 断点续传。

数据流：解析 → 切分 → 写 SQLite(indexing) → Embedding(批量+重试) → 写 ChromaDB → 置 indexed。
任一步失败 → 置 failed/embedding_failed，可从断点继续。
"""
from __future__ import annotations

import hashlib
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from core import db as db_mod
from core.db import ST_EMBEDDING_FAILED, ST_FAILED, ST_INDEXED, ST_INDEXING, Chunk
from core.indexer import Indexer
from core.loader import load_document, supported_exts
from core.logging_setup import get_logger
from core.splitter import split_blocks

log = get_logger("ingest")

# 嵌入请求全局串行，避免撞 API 限速
_embed_lock = threading.Lock()


class IngestEngine:
    def __init__(self, cfg, database: db_mod.Database, indexer: Indexer, embedder) -> None:
        self.cfg = cfg
        self.db = database
        self.indexer = indexer
        self.embedder = embedder

    # ---------- 单文件处理 ----------
    def process_file(self, path: Path, source_name: str | None = None) -> dict:
        """返回处理结果摘要。异常不抛出，记录到 file.status。"""
        start = time.time()
        path = Path(path)
        ext = path.suffix.lower()
        try:
            if ext not in self.cfg.ingest.get("allowed_exts", supported_exts()):
                return {"path": str(path), "status": "skipped", "reason": "ext_not_allowed"}

            content_hash, mtime = self._hash_file(path)
            file, is_new = self.db.upsert_file(
                str(path), content_hash, mtime, ext, source_name=source_name
            )

            if not is_new and file.status == ST_INDEXED:
                return {"path": str(path), "status": ST_INDEXED, "skipped": True}

            # 内容级去重：同一 hash 已被其它文件索引过（查重与占用在同一临界区内，
            # 否则并发导入时同内容文件会全部入库）
            dup = self.db.claim_by_hash(file.id, content_hash)
            if dup:
                # 该文件可能"曾经"被索引过（内容改成与别人相同），旧块/旧向量必须清掉，
                # 否则状态虽是 duplicate，旧内容仍会被召回到引用里（幽灵内容）
                self._purge_artifacts(file.id)
                self.db.mark_file_status(
                    file.id, db_mod.ST_DUPLICATE,
                    f"内容与 {getattr(dup, 'source_name', None) or dup.name} 重复",
                )
                return {"path": str(path), "status": db_mod.ST_DUPLICATE}

            blocks = load_document(path, self.cfg)
            chunks = split_blocks(
                blocks,
                chunk_size=self.cfg.splitter.get("chunk_size", 800),
                overlap=self.cfg.splitter.get("overlap", 100),
                min_chunk_size=self.cfg.splitter.get("min_chunk_size", 60),
                max_parent_tokens=self.cfg.splitter.get("max_parent_tokens", 2000),
            )
            new_ids = self.db.replace_chunks(file.id, chunks)
            for c, new_id in zip(chunks, new_ids):
                c.id = new_id

            # 只有叶子块进向量库/BM25；父块留在 SQLite 里供检索时展开上下文。
            # 父块也嵌入会造成同一段内容在候选池里重复占位，且命中父块时无法再展开。
            leaves = [c for c in chunks if c.parent_id is not None]
            if not leaves:
                raise ValueError("切分未产出可检索块（文档可能只有标题或空内容）")

            # 嵌入（批量 + 串行 + 指数退避重试）
            try:
                with _embed_lock:
                    embs = self.embedder.embed(
                        [c.text for c in leaves],
                        batch_size=self.cfg.embedding.get("batch_size", 64),
                    )
            except Exception as e:
                self.db.mark_file_status(file.id, ST_EMBEDDING_FAILED, str(e))
                log.error("embed_failed", file=str(path), error=str(e))
                return {"path": str(path), "status": ST_EMBEDDING_FAILED, "error": str(e)}

            if len(embs) != len(leaves):
                raise ValueError(f"嵌入数量不匹配: {len(embs)} vs {len(leaves)}")
            # 先清旧向量再写新，避免幽灵块：文件重索引后旧向量不能留在向量库参与检索
            self.indexer.delete_doc(file.id)
            display_name = source_name or file.source_name or Path(path).name
            self.indexer.add_chunks(file.id, display_name, leaves, embs)
            self.db.mark_file_status(file.id, ST_INDEXED)
            self.db.set_meta("embedding_model", self.embedder.name)
            self.db.set_meta("embedding_dim", self.embedder.dim)
            dt = (time.time() - start) * 1000
            log.info("file_indexed", file=str(path), chunks=len(leaves), parents=len(chunks) - len(leaves), ms=round(dt, 1))
            return {"path": str(path), "status": ST_INDEXED, "chunks": len(leaves), "ms": round(dt, 1)}
        except Exception as e:
            # upsert_file 之前抛错时 file 未定义，不能用 file.id —— 用 path 反查兜底，
            # 否则返回值说 failed 而库里仍是 pending，该记录会永远重试且永不推进
            file = locals().get("file") or self.db.find_file_by_path(str(path))
            if file is not None:
                self.db.mark_file_status(file.id, ST_FAILED, str(e))
            log.error("file_failed", path=str(path), error=str(e))
            return {"path": str(path), "status": ST_FAILED, "error": str(e)}

    # ---------- 批量 ----------
    def ingest_paths(self, paths: list[Path], source_names: list[str] | None = None) -> list[dict]:
        results: list[dict] = []
        names = source_names if source_names is not None else [None] * len(paths)
        if len(names) != len(paths):
            names = [None] * len(paths)
        workers = self.cfg.ingest.get("workers", 8)
        if workers > 1 and len(paths) > 1:
            with ThreadPoolExecutor(max_workers=workers) as ex:
                futures = {
                    ex.submit(self.process_file, p, names[i]): (p, names[i])
                    for i, p in enumerate(paths)
                }
                for f in as_completed(futures):
                    try:
                        results.append(f.result())
                    except Exception as e:  # 理论不会发生
                        results.append({"path": str(futures[f][0]), "status": ST_FAILED, "error": str(e)})
        else:
            for p, sn in zip(paths, names):
                results.append(self.process_file(p, sn))
        return results

    def scan_dir(self, directory: Path) -> list[Path]:
        exts = tuple(self.cfg.ingest.get("allowed_exts", supported_exts()))
        return sorted(
            p for p in directory.rglob("*") if p.is_file() and p.suffix.lower() in exts
        )

    def ingest_directory(self, directory: Path) -> list[dict]:
        files = self.scan_dir(directory)
        log.info("ingest_dir_scan", dir=str(directory), files=len(files))
        return self.ingest_paths(files)

    def resume_failed(self) -> list[dict]:
        """断点续传：重试 failed / embedding_failed。"""
        files = self.db.files_needing_index()
        return self.ingest_paths([Path(f.path) for f in files])

    # ---------- 删除 ----------
    def delete_file(self, file_id: int, reindex_duplicates: bool = True) -> None:
        """删除文档及其衍生索引。

        重要：同内容的副本此前被判为 duplicate、没有落任何索引。删掉正本后它们
        就再也没有来源了（内容凭空消失且不会被续传重试），因此这里必须把同 hash
        的副本置回 pending 并重新索引，把知识库内容接续上。
        """
        file = self.db.get_file(file_id)
        if not file:
            return
        content_hash = file.content_hash
        self._purge_artifacts(file_id)
        self.db.delete_file(file_id)
        if file.path.startswith(str(self.cfg.raw_dir)):
            try:
                Path(file.path).unlink(missing_ok=True)
            except OSError as e:  # pragma: no cover
                log.warning("raw_delete_failed", path=file.path, error=str(e))
        log.info("file_deleted", file_id=file_id, path=file.path)

        if not reindex_duplicates or not content_hash:
            return
        restored = self.db.restore_duplicates_by_hash(content_hash, exclude_id=file_id)
        if not restored:
            return
        log.info("duplicates_restored", count=len(restored), hash=content_hash[:8])
        for dup in restored:
            p = Path(dup.path)
            if not p.exists():
                self.db.mark_file_status(dup.id, ST_FAILED, "原始文件已不存在，无法恢复索引")
                continue
            self.process_file(p, source_name=getattr(dup, "source_name", None))

    def _purge_artifacts(self, file_id: int) -> None:
        """清掉某文档的衍生索引（向量 + 块），用于删除与"退化为重复"两条路径。"""
        try:
            self.indexer.delete_doc(file_id)
        except Exception as e:  # 向量库缺失时不应阻断主流程
            log.warning("purge_vectors_failed", file_id=file_id, error=str(e))
        self.db.delete_chunks_of_file(file_id)

    # ---------- 从 SSOT 重建（不重新解析源文件） ----------
    def reindex_from_db(self, doc_ids: list[int] | None = None, progress_cb=None) -> list[dict]:
        """完全基于 SQLite 中已存的块重建向量库。

        这是 SSOT 应有的重建方式：源文件被移动/删除也能恢复，重建过程不依赖解析器。
        返回与 ingest_paths 同构的结果列表（每项含 status）。
        progress_cb(done, total, result) 可选，用于 UI 显示真实进度。
        """
        results: list[dict] = []
        files = (
            self.db.all_indexed_files()
            if doc_ids is None
            else [f for f in (self.db.get_file(i) for i in doc_ids) if f is not None]
        )
        total = len(files)
        for n, file in enumerate(files, 1):
            try:
                chunks = self.db.get_doc_chunks(file.id)
                leaves = [c for c in chunks if c.parent_id is not None]
                if not leaves:
                    self.db.mark_file_status(
                        file.id, ST_EMBEDDING_FAILED, "库中没有可检索块，请重新导入该文档"
                    )
                    results.append({"path": file.path, "status": ST_EMBEDDING_FAILED,
                                    "error": "无叶块"})
                    continue
                self.db.mark_file_status(file.id, ST_INDEXING)
                try:
                    with _embed_lock:
                        embs = self.embedder.embed(
                            [c.text for c in leaves],
                            batch_size=self.cfg.embedding.get("batch_size", 64),
                        )
                except Exception as e:
                    self.db.mark_file_status(file.id, ST_EMBEDDING_FAILED, str(e))
                    results.append({"path": file.path, "status": ST_EMBEDDING_FAILED, "error": str(e)})
                    continue
                if len(embs) != len(leaves):
                    raise ValueError(f"嵌入数量不匹配: {len(embs)} vs {len(leaves)}")
                display_name = file.source_name or file.name
                self.indexer.delete_doc(file.id)
                self.indexer.add_chunks(file.id, display_name, leaves, embs)
                self.db.mark_file_status(file.id, ST_INDEXED)
                results.append({"path": file.path, "status": ST_INDEXED, "chunks": len(leaves)})
            except Exception as e:
                self.db.mark_file_status(file.id, ST_FAILED, str(e))
                log.error("reindex_from_db_failed", file_id=file.id, error=str(e))
                results.append({"path": file.path, "status": ST_FAILED, "error": str(e)})
            finally:
                if progress_cb is not None:
                    try:
                        progress_cb(n, total, results[-1] if results else {})
                    except Exception:  # 进度回调异常不应影响重建
                        pass
        if results:
            self.db.set_meta("embedding_model", self.embedder.name)
            self.db.set_meta("embedding_dim", self.embedder.dim)
        log.info("reindex_from_db_done", total=len(results),
                 ok=sum(1 for r in results if r["status"] == ST_INDEXED))
        return results

    # ---------- 工具 ----------
    @staticmethod
    def _hash_file(path: Path) -> tuple[str, float]:
        h = hashlib.md5()
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        return h.hexdigest(), path.stat().st_mtime
