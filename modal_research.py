"""Private-artifact, same-origin Modal deployment of frozen GoodNews research."""
from __future__ import annotations

from pathlib import Path

import modal


ROOT = Path(__file__).resolve().parent
app = modal.App("goodnews-historical-research")
volume = modal.Volume.from_name("goodnews-research-inference", create_if_missing=False)

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("libgomp1")
    .pip_install("torch==2.10.0+cpu", index_url="https://download.pytorch.org/whl/cpu")
    .pip_install(
        "numpy==1.26.4", "pandas==2.3.3", "pyarrow==25.0.0",
        "scikit-learn==1.7.2", "lightgbm==4.7.0", "faiss-cpu==1.16.1",
        "fastapi==0.169.1", "psycopg[binary,pool]>=3.2,<4",
    )
    .env({"PYTHONPATH": "/app:/app/src", "GOODNEWS_ROOT": "/app/private/bundle",
          "GOODNEWS_FRONTEND_DIR": "/app/frontend", "GOODNEWS_SYNTHETIC_DEMO": "false",
          "GOODNEWS_COOKIE_SECURE": "true", "GOODNEWS_CORS_ORIGINS": "",
          "GOODNEWS_ALLOWED_CLIENT_CIDRS": "0.0.0.0/0,::/0",
          "GOODNEWS_RATE_LIMIT_PER_MINUTE": "120", "SESSION_TTL_DAYS": "30"})
    .add_local_dir(str(ROOT / "src"), remote_path="/app/src")
    .add_local_dir(str(ROOT / "backend"), remote_path="/app/backend")
    .add_local_dir(str(ROOT / "frontend/dist"), remote_path="/app/frontend")
)


@app.function(
    image=image,
    cpu=1,
    memory=2048,
    min_containers=0,
    max_containers=1,
    scaledown_window=30,
    volumes={"/app/private": volume.with_mount_options(read_only=True)},
    secrets=[modal.Secret.from_name("goodnews-neon")],
)
@modal.concurrent(max_inputs=5)
@modal.asgi_app()
def web():
    from backend.app import create_app

    return create_app()
