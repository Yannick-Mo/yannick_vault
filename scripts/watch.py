"""目录监听（可选）：watchdog 监控新增/修改文件，自动增量索引。

用法：python scripts/watch.py <dir>
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import watchdog.events
import watchdog.observers

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from config import get_config
from core.logging_setup import setup_logging
from core.services import Services


class IngestHandler(watchdog.events.FileSystemEventHandler):
    def __init__(self, svc: Services) -> None:
        self.svc = svc
        self._debounce: dict[str, float] = {}

    def on_created(self, event):
        self._handle(event)

    def on_modified(self, event):
        self._handle(event)

    def _handle(self, event):
        if event.is_directory:
            return
        path = Path(event.src_path)
        exts = tuple(self.svc.cfg.ingest.get("allowed_exts", []))
        if path.suffix.lower() not in exts:
            return
        # 简单的写入去抖：10 秒内同路径只处理一次
        now = time.time()
        if self._debounce.get(str(path), 0) + 10 > now:
            return
        self._debounce[str(path)] = now
        print(f"[watch] 检测到 {path}")
        result = self.svc.ingest.process_file(path)
        print(f"[watch] {result['path']} -> {result['status']}")


def main() -> None:
    if len(sys.argv) < 2:
        print("用法：python scripts/watch.py <dir>")
        sys.exit(1)
    directory = Path(sys.argv[1])
    if not directory.is_dir():
        print(f"目录不存在: {directory}")
        sys.exit(1)

    cfg = get_config()
    setup_logging(cfg.logs_dir)
    svc = Services(cfg)

    observer = watchdog.observers.Observer()
    observer.schedule(IngestHandler(svc), str(directory), recursive=True)
    observer.start()
    print(f"正在监听 {directory}（Ctrl+C 停止）…")
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        observer.stop()
    observer.join()


if __name__ == "__main__":
    main()
