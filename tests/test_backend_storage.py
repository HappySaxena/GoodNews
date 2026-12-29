from concurrent.futures import ThreadPoolExecutor

import pytest

from backend.storage import SessionStore


def test_session_persistence_renewal_expiration_and_isolation(tmp_path):
    now = [1000]
    db = tmp_path / "live.sqlite"
    store = SessionStore(db, ttl_days=1, clock=lambda: now[0])
    a = store.create(["Sports"])
    b = store.create()
    assert a["id"] != b["id"]
    assert a["expires_at"] == 87400
    store.record_impression(a["id"], "impression-a", ["N1", "N2"])
    assert store.record_event(a["id"], "event-1", "impression-a", "N1", "click") == "recorded"
    assert SessionStore(db, ttl_days=1, clock=lambda: now[0]).history(a["id"])[0]["article_id"] == "N1"
    assert store.history(b["id"]) == []
    with pytest.raises(PermissionError):
        store.record_event(b["id"], "event-2", "impression-a", "N1", "click")
    now[0] += 500
    renewed, created = store.resolve(a["id"])
    assert not created and renewed["expires_at"] == now[0] + 86400
    now[0] = renewed["expires_at"]
    replacement, created = store.resolve(a["id"])
    assert created and replacement["id"] != a["id"]
    assert store.get(a["id"]) is None
    assert store.cleanup_expired() == 0  # new-session creation already removed expired rows


def test_events_are_idempotent_and_reset_removes_preferences(tmp_path):
    store = SessionStore(tmp_path / "live.sqlite")
    token = store.create(["News"])["id"]
    store.record_impression(token, "imp", ["N1", "N2"])
    assert store.record_event(token, "one", "imp", "N1", "exposure") == "recorded"
    assert store.record_event(token, "one", "imp", "N1", "exposure") == "duplicate"
    assert store.record_event(token, "other", "imp", "N1", "exposure") == "duplicate"
    with pytest.raises(ValueError):
        store.record_event(token, "one", "imp", "N2", "click")
    with pytest.raises(PermissionError):
        store.record_event(token, "bad", "imp", "N9", "click")
    assert store.record_event(token, "click", "imp", "N1", "click") == "recorded"
    assert len(store.history(token)) == 1
    store.reset(token)
    assert store.history(token) == []
    assert store.get(token)["categories_json"] == "[]"
    assert store.live_counts()["confirmed_clicks"] == 0


def test_concurrent_impressions(tmp_path):
    store = SessionStore(tmp_path / "live.sqlite")
    token = store.create()["id"]
    with ThreadPoolExecutor(max_workers=5) as pool:
        list(pool.map(lambda i: store.record_impression(token, f"imp-{i}", [f"N{i}"]), range(20)))
    assert store.live_counts()["returned_impressions"] == 20


def test_rolling_thirty_day_expiry(tmp_path):
    now = [1000000]
    store = SessionStore(tmp_path / "thirty.sqlite", ttl_days=30, clock=lambda: now[0])
    original = store.create()["id"]
    now[0] += 29 * 86400
    renewed, created = store.resolve(original)
    assert not created and renewed["expires_at"] == now[0] + 30 * 86400
    now[0] += 29 * 86400
    assert store.resolve(original)[1] is False
    now[0] += 30 * 86400
    replacement, created = store.resolve(original)
    assert created and replacement["id"] != original


def test_five_distinct_clicks_persist_and_deduplicate(tmp_path):
    now = [2000]
    db = tmp_path / "five.sqlite"
    store = SessionStore(db, ttl_days=30, clock=lambda: now[0])
    token = store.create()["id"]
    articles = ["N101", "N102", "N103", "N104", "N105"]
    store.record_impression(token, "imp-1", articles[:2])
    for aid in articles[:2]:
        now[0] += 10
        assert store.record_event(token, f"evt-{aid}", "imp-1", aid, "click") == "recorded"
    # Subsequent impressions (e.g. popular, search, related) record additional distinct clicks
    for idx, aid in enumerate(articles[2:], start=2):
        now[0] += 10
        store.record_impression(token, f"imp-{idx}", [aid])
        assert store.record_event(token, f"evt-{aid}", f"imp-{idx}", aid, "click") == "recorded"
    # Repeated click on the same (impression, article) returns duplicate
    assert store.record_event(token, "evt-repeat-same-imp", "imp-1", "N101", "click") == "duplicate"
    # Repeated click on an already-clicked article in a new impression updates timestamp without duplicating history
    now[0] += 10
    store.record_impression(token, "imp-repeat", ["N101"])
    assert store.record_event(token, "evt-repeat-new-imp", "imp-repeat", "N101", "click") == "recorded"
    reloaded = SessionStore(db, ttl_days=30, clock=lambda: now[0]).history(token)
    assert [row["article_id"] for row in reloaded] == ["N102", "N103", "N104", "N105", "N101"]
