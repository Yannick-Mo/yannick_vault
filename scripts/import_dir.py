"""目录批量导入。用法：python scripts/import_dir.py <dir>"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from config import get_config
from core.logging_setup import setup_logging
from core.services import Services


def main() -> None:
    parser = argparse.ArgumentParser(description="递归扫描目录并摄入")
    parser.add_argument("directory", help="要扫描的目录")
    args = parser.parse_args()

    cfg = get_config()
    setup_logging(cfg.logs_dir)
    svc = Services(cfg)
    svc.cfg.ensure_dirs()

    directory = Path(args.directory)
    if not directory.is_dir():
        print(f"[ERROR] 目录不存在: {directory}")
        sys.exit(1)

    files = svc.ingest.scan_dir(directory)
    print(f"发现 {len(files)} 个文件，开始摄入…")
    results = svc.ingest.ingest_paths(files)

    ok = sum(1 for r in results if r["status"] == "indexed")
    failed = sum(1 for r in results if r["status"] in ("failed", "embedding_failed"))
    dup = sum(1 for r in results if r["status"] == "duplicate")
    print(f"完成：成功 {ok}，失败 {failed}，重复 {dup}")
    for r in results:
        if r["status"] in ("failed", "embedding_failed"):
            print(f"  [失败] {r['path']}: {r.get('error')}")


if __name__ == "__main__":
    main()
