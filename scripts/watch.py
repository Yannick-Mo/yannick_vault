"""目录监听（可选）：watchdog 监控新增/修改文件，自动增量索引。

用法：python scripts/watch.py <dir>

实现要点：
- watchdog 的回调线程只做"去抖 + 入队"，绝不在回调里同步跑嵌入
  （嵌入可能耗时数十秒，会让事件队列积压甚至丢事件）；
- 真正的摄入在单独的工作线程里串行执行（ingest 内部已经并行嵌入）；
- 去抖表只在锁内访问，回调线程之间不会互相踩。
"""
from __future__ import annotations

import queue
import sys
import threading
import time
from pathlib import Path

import watchdog.events
import watchdog.observers

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from config import get_config
from core.logging_setup import setup_logging
from core.services import Services

DEBOUNCE_SEC = 10.0


class IngestHandler(watchdog.events.FileSystemEventHandler):
    """把待处理文件推入队列；实际摄入由 IngestWorker 的线程完成。"""

    def __init__(self, svc: Services, work_queue: "queue.Queue[Path]") -> None:
        self.svc = svc
        self.queue = work_queue
        self._debounce: dict[str, float] = {}
        self._lock = threading.Lock()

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
        now = time.time()
        key = str(path)
        with self._lock:  # 去抖表可能被多个回调线程同时访问
            if self._debounce.get(key, 0.0) + DEBOUNCE_SEC > now:
                return
            self._debounce[key] = now
        print(f"[watch] 检测到 {path}")
        try:
            self.queue.put_nowait(path)
        except queue.Full:  # pragma: no cover
            print(f"[watch] 队列已满，跳过 {path}")


class IngestWorker(threading.Thread):
    """串行消费待处理文件（ingest 内部并发嵌入，这里不需要再并行）。"""

    def __init__(self, svc: Services, work_queue: "queue.Queue[Path]") -> None:
        super().__init__(name="ingest-worker", daemon=True)
        self.svc = svc
        self.queue = work_queue

    def run(self) -> None:
        while True:
            item = self.queue.get()
            try:
                if item is None:  # 停止信号
                    return
                result = self.svc.ingest.process_file(item)
                print(f"[watch] {result.get('path')} -> {result.get('status')}")
            except Exception as e:  # 单个文件失败不能拖垮监听进程
                print(f"[watch] 处理失败：{e}")
            finally:
                self.queue.task_done()

    def stop(self) -> None:
        self.queue.put(None)


def main() -> int:
    if len(sys.argv) < 2:
        print("用法：python scripts/watch.py <dir>")
        return 1
    directory = Path(sys.argv[1])
    if not directory.is_dir():
        print(f"目录不存在: {directory}")
        return 1

    cfg = get_config()
    setup_logging(cfg.logs_dir)
    svc = Services(cfg)

    work_queue: "queue.Queue[Path]" = queue.Queue(maxsize=1000)
    worker = IngestWorker(svc, work_queue)
    worker.start()

    observer = watchdog.observers.Observer()
    observer.schedule(IngestHandler(svc, work_queue), str(directory), recursive=True)
    observer.start()
    print(f"正在监听 {directory}（Ctrl+C 停止）…")
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        print("\n收到停止信号，正在退出…")
    finally:
        observer.stop()
        worker.stop()
        observer.join()
        worker.join(timeout=DEBOUNCE_SEC * 3)
    return 0


if __name__ == "__main__":
    sys.exit(main())
