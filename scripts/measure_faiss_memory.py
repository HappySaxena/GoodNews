"""Measure index-load RSS in isolated processes; requires psutil."""
import json
import subprocess
import sys
from pathlib import Path

code = """import faiss, json, os, psutil, sys
p = psutil.Process(os.getpid())
before = p.memory_info().rss
index = faiss.read_index(sys.argv[1])
after = p.memory_info().rss
print(json.dumps({'rss_delta_bytes': after - before, 'ntotal': index.ntotal}))
"""
results = {}
for kind in ("flat", "hnsw"):
    path = Path("artifacts/faiss") / kind / "index.faiss"
    result = subprocess.run([sys.executable, "-c", code, str(path)], capture_output=True, text=True, check=True)
    results[kind] = {**json.loads(result.stdout), "disk_bytes": path.stat().st_size}
target = Path("reports/faiss/index_memory.json")
target.parent.mkdir(parents=True, exist_ok=True)
target.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
print(json.dumps(results, indent=2))
