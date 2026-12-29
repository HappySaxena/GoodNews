"""Measure real frozen-model load and inference RSS without changing artifacts."""
from __future__ import annotations

import json
import os
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import psutil
from fastapi.testclient import TestClient

from backend.app import Settings, create_app


def main() -> None:
    process = psutil.Process()
    samples: list[int] = []
    stop = threading.Event()

    def sample() -> None:
        while not stop.wait(0.01):
            samples.append(process.memory_info().rss)

    watcher = threading.Thread(target=sample, daemon=True)
    start = time.perf_counter()
    watcher.start()
    try:
        with tempfile.TemporaryDirectory() as tmp:
            app = create_app(Settings(root=Path(__file__).resolve().parents[1],
                                      db_path=Path(tmp) / "sessions.sqlite"))
            with TestClient(app) as client:
                loaded_seconds = time.perf_counter() - start
                ready = client.get("/health/ready")
                ready.raise_for_status()
                loaded_rss = process.memory_info().rss
                load_peak = max(samples + [loaded_rss])
                samples.clear()
                durations = []
                for _ in range(5):
                    tick = time.perf_counter()
                    response = client.get("/api/feed")
                    response.raise_for_status()
                    assert len(response.json()["articles"]) == 20
                    durations.append((time.perf_counter() - tick) * 1000)
                samples.clear()
                def feed_once(_):
                    tick = time.perf_counter()
                    result = client.get("/api/feed")
                    result.raise_for_status()
                    return (time.perf_counter() - tick) * 1000
                with ThreadPoolExecutor(max_workers=5) as executor:
                    concurrent_durations = list(executor.map(feed_once, range(10)))
                report = {"startup_seconds": loaded_seconds,
                          "rss_after_load_bytes": loaded_rss,
                          "peak_load_rss_bytes": load_peak,
                          "peak_inference_rss_bytes": max(samples + [process.memory_info().rss]),
                          "feed_latency_ms": durations,
                          "concurrent_5_feed_latency_ms": concurrent_durations,
                          "render_free_limit_bytes": 512 * 1024 * 1024,
                          "pid": os.getpid()}
                print(json.dumps(report, indent=2))
    finally:
        stop.set()
        watcher.join()


if __name__ == "__main__":
    main()
