"""Disposable integration check on the currently selected Neon test branch."""
from __future__ import annotations

import time
from pathlib import Path
from uuid import uuid4

from backend.postgres_storage import PostgresSessionStore


def database_url() -> str:
    for line in Path(".env.local").read_text(encoding="utf-8").splitlines():
        if line.startswith("DATABASE_URL="):
            return line.partition("=")[2].strip().strip('"')
    raise RuntimeError("DATABASE_URL missing from ignored .env.local")


def main() -> None:
    now = [int(time.time())]
    store = PostgresSessionStore(database_url(), ttl_days=1, clock=lambda: now[0])
    other = PostgresSessionStore(database_url(), ttl_days=1, clock=lambda: now[0])
    a, b = store.create(["Science"]), store.create()
    assert a["id"] != b["id"]
    impression = str(uuid4())
    article = "TEST_ARTICLE_" + uuid4().hex
    store.record_impression(a["id"], impression, [article])
    event = str(uuid4())
    assert store.record_event(a["id"], event, impression, article, "click") == "recorded"
    assert store.record_event(a["id"], event, impression, article, "click") == "duplicate"
    assert other.history(a["id"])[0]["article_id"] == article
    assert other.history(b["id"]) == []
    try:
        store.record_event(b["id"], str(uuid4()), impression, article, "click")
    except PermissionError:
        pass
    else:
        raise AssertionError("cross-session feedback accepted")
    store.reset(a["id"])
    assert other.history(a["id"]) == []
    assert other.get(a["id"])["categories_json"] == "[]"
    now[0] += 86401
    store.cleanup_expired()
    assert other.get(a["id"]) is None
    assert other.get(b["id"]) is None
    store.close()
    other.close()
    print("PASS Neon persistence across store instances, click, idempotency, isolation, reset, expiry")


if __name__ == "__main__":
    main()
