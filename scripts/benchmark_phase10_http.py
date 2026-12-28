"""Measure real loopback HTTP latency of the frozen research API, including contention.

Starts one local Uvicorn worker with a temporary live SQLite database. No test labels
are opened and no model is trained. The server is stopped even if a request fails.
"""
from __future__ import annotations

import json
import os
import platform
import socket
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from uuid import uuid4

import httpx
import psutil

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/production/api_http_benchmark.json"


def percentile(values, p):
    ordered = sorted(values)
    position = (len(ordered) - 1) * p / 100
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)


def summarize(values):
    return {"count": len(values), "p50_ms": percentile(values, 50),
            "p95_ms": percentile(values, 95), "p99_ms": percentile(values, 99),
            "max_ms": max(values), "mean_ms": sum(values) / len(values)}


def timed_feed(base, *, cookie=None):
    with httpx.Client(base_url=base, timeout=120.0, cookies=cookie) as client:
        start = time.perf_counter()
        response = client.get("/api/feed?limit=20")
        elapsed = (time.perf_counter() - start) * 1000
        response.raise_for_status()
        data = response.json()
        if len(data["articles"]) != 20 or data["candidate_count"] != 500:
            raise ValueError("API returned an incomplete feed")
        return elapsed, data["impression_id"]


def main():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    with tempfile.TemporaryDirectory(prefix="goodnews-phase10-") as temp:
        log_path = Path(temp) / "uvicorn.log"
        env = os.environ.copy()
        env.update({"GOODNEWS_ROOT": str(ROOT), "GOODNEWS_DB_PATH": str(Path(temp) / "live.sqlite"),
                    "GOODNEWS_SYNTHETIC_DEMO": "false", "PYTHONPATH": str(ROOT / "src")})
        with log_path.open("wb") as log:
            process = subprocess.Popen([sys.executable, "-m", "uvicorn", "backend.app:app",
                "--host", "127.0.0.1", "--port", str(port), "--workers", "1", "--no-access-log"],
                cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
            try:
                base = f"http://127.0.0.1:{port}"
                started = time.perf_counter()
                for _ in range(180):
                    if process.poll() is not None:
                        raise RuntimeError(f"API exited at startup: {log_path.read_text(errors='replace')[-4000:]}")
                    try:
                        response = httpx.get(base + "/health/ready", timeout=2)
                        if response.status_code == 200 and response.json()["ready"]:
                            break
                    except httpx.HTTPError:
                        pass
                    time.sleep(1)
                else:
                    raise TimeoutError(f"API did not become ready: {log_path.read_text(errors='replace')[-4000:]}")
                startup_seconds = time.perf_counter() - started
                child = psutil.Process(process.pid)
                rss_ready = child.memory_info().rss
                samples = {}
                ids = set()
                for label, count in (("sequential_cold_feed", 60),):
                    times = []
                    for _ in range(count):
                        elapsed, impression = timed_feed(base)
                        times.append(elapsed)
                        if impression in ids:
                            raise AssertionError("duplicate impression ID")
                        ids.add(impression)
                    samples[label] = summarize(times)
                for workers, count in ((5, 30), (10, 40)):
                    with ThreadPoolExecutor(max_workers=workers) as pool:
                        results = list(pool.map(lambda _: timed_feed(base), range(count)))
                    times = [item[0] for item in results]
                    if any(impression in ids for _, impression in results):
                        raise AssertionError("duplicate concurrent impression ID")
                    ids.update(impression for _, impression in results)
                    samples[f"concurrent_{workers}_workers"] = summarize(times)
                with httpx.Client(base_url=base, timeout=120) as client:
                    initial = client.get("/api/feed").json()
                    clicked = initial["articles"][0]["article_id"]
                    event = client.post("/api/events", json={"impression_id": initial["impression_id"],
                        "article_id": clicked, "event_id": str(uuid4()), "event_type": "click"})
                    event.raise_for_status()
                    history_times = []
                    for _ in range(40):
                        start = time.perf_counter()
                        response = client.get("/api/feed?limit=20")
                        history_times.append((time.perf_counter() - start) * 1000)
                        response.raise_for_status()
                        if clicked in {row["article_id"] for row in response.json()["articles"]}:
                            raise AssertionError("history exclusion failed")
                    samples["sequential_clicked_feed"] = summarize(history_times)
                result = {"method": "warm real HTTP over 127.0.0.1, one Uvicorn worker; complete GET /api/feed request",
                    "startup_seconds": startup_seconds, "samples": samples, "failed_requests": 0,
                    "unique_impressions": len(ids) + 41,
                    "hardware": {"platform": platform.platform(), "processor": platform.processor(),
                                 "physical_cpus": psutil.cpu_count(logical=False),
                                 "logical_cpus": psutil.cpu_count(), "ram_bytes": psutil.virtual_memory().total,
                                 "server_rss_ready_bytes": rss_ready,
                                 "server_rss_after_bytes": child.memory_info().rss},
                    "frozen_configuration": "70/20/10 retrieval K500; LambdaMART; MMR 0.85; 20 articles",
                    "database": "temporary anonymous SQLite; deleted after benchmark"}
                OUT.parent.mkdir(parents=True, exist_ok=True)
                OUT.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
                print(json.dumps(result, indent=2))
            finally:
                process.terminate()
                try:
                    process.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=5)


if __name__ == "__main__":
    main()
