"""重建索引：从 SQLite（SSOT）全量重建向量库。

用法：python scripts/rebuild_index.py
更换 Embedding 模型（维度变化）后必须执行一次。

实现要点：直接使用 SQLite 中已存的叶子块重新嵌入，**不再重新解析源文件**。
这样即使原始文件被移动或删除，知识库内容依然可以完整重建。
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from config import get_config
from core.logging_setup import setup_logging
from core.services import Services


def main() -> int:
    cfg = get_config()
    setup_logging(cfg.logs_dir)
    svc = Services(cfg)

    files = svc.db.all_indexed_files()
    if not files:
        print("知识库为空（没有已索引文档），无需重建。")
        return 0
    leaves = svc.db.count_retrievable_chunks()
    print(f"清空向量库，从 SQLite 重建 {len(files)} 个文档 / {leaves} 个可检索块…")
    svc.indexer.reset()

    results = svc.reindex_all()
    ok = sum(1 for r in results if r["status"] == "indexed")
    fail = sum(1 for r in results if r["status"] in ("failed", "embedding_failed"))
    print(f"重建完成：成功 {ok}，失败 {fail}")
    for r in results:
        if r["status"] in ("failed", "embedding_failed"):
            print(f"  [失败] {r['path']}: {r.get('error')}")
    return 1 if fail else 0


if __name__ == "__main__":
    sys.exit(main())
