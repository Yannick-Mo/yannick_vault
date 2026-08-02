"""重建索引：清空 ChromaDB，从 SQLite（SSOT）全量重建向量。

用法：python scripts/rebuild_index.py
更换 Embedding 模型（维度变化）后必须执行一次。
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from config import get_config
from core.logging_setup import setup_logging
from core.services import Services


def main() -> None:
    cfg = get_config()
    setup_logging(cfg.logs_dir)
    svc = Services(cfg)

    files = svc.db.all_indexed_files()
    print(f"清空向量库，重建 {len(files)} 个文档的索引…")
    svc.indexer.reset()
    svc.db.mark_all_indexed_as_pending()

    paths = [Path(f.path) for f in files]
    results = svc.ingest.ingest_paths(paths)
    ok = sum(1 for r in results if r["status"] == "indexed")
    fail = sum(1 for r in results if r["status"] in ("failed", "embedding_failed"))
    print(f"重建完成：成功 {ok}，失败 {fail}")
    for r in results:
        if r["status"] in ("failed", "embedding_failed"):
            print(f"  [失败] {r['path']}: {r.get('error')}")


if __name__ == "__main__":
    main()
