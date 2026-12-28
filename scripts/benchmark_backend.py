"""Benchmark local, in-process FastAPI requests against frozen artifacts."""
from __future__ import annotations

import asyncio
import json
import platform
import sys
import tempfile
from pathlib import Path
from time import perf_counter

import numpy as np
import psutil
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend.app import Settings, create_app


def summary(values):
    return {"count": len(values), **{f"p{percentile}_ms": float(np.percentile(values, percentile))
                                     for percentile in (50, 95, 99)}}


def main():
    if sys.platform == "win32":
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
    root = Path(__file__).resolve().parents[1]
    report = root / "reports/backend"
    report.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as directory:
        app = create_app(Settings(root, Path(directory) / "benchmark.sqlite"))
        with TestClient(app) as client:
            if client.get("/health").status_code != 200:
                raise RuntimeError(f"frozen backend unavailable: {app.state.error}")
            samples = {"cold_start_feed": [], "history_feed": [], "article_search": [], "analytics": []}
            for _ in range(30):
                for name, path in (("cold_start_feed", "/api/feed"),
                                   ("article_search", "/api/articles?page_size=20"),
                                   ("analytics", "/api/analytics")):
                    start = perf_counter()
                    response = client.get(path)
                    elapsed = (perf_counter() - start) * 1000
                    if response.status_code != 200:
                        raise RuntimeError(f"{path}: {response.status_code} {response.text}")
                    samples[name].append(elapsed)
            response = client.get("/api/feed")
            from uuid import uuid4
            payload = {"event_id": str(uuid4()), "impression_id": response.json()["impression_id"],
                       "article_id": response.json()["articles"][0]["article_id"], "event_type": "click"}
            if client.post("/api/events", json=payload).status_code != 200:
                raise RuntimeError("benchmark click failed")
            for _ in range(30):
                start = perf_counter()
                response = client.get("/api/feed")
                elapsed = (perf_counter() - start) * 1000
                if response.status_code != 200:
                    raise RuntimeError(f"history feed: {response.status_code}")
                samples["history_feed"].append(elapsed)
            output = {"method": "in-process FastAPI TestClient; warm loaded artifacts; sequential requests",
                      "samples": {key: summary(value) for key, value in samples.items()},
                      "hardware": {"processor": platform.processor(), "logical_cpus": psutil.cpu_count(),
                                   "physical_cpus": psutil.cpu_count(logical=False),
                                   "ram_bytes": psutil.virtual_memory().total,
                                   "process_rss_bytes": psutil.Process().memory_info().rss}}
    (report / "api_latency.json").write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
