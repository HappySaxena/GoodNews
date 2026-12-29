"""In-process integration checks run against the frozen trained artefacts."""
import asyncio
import sys
from pathlib import Path
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient

from backend.app import Settings, create_app

if sys.platform == "win32":
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    root = Path(__file__).resolve().parents[1]
    app = create_app(Settings(root, tmp_path_factory.mktemp("api") / "live.sqlite"))
    with TestClient(app) as test_client:
        assert test_client.get("/health").json()["ready"] is True, getattr(app.state, "error", None)
        yield test_client


def test_full_feed_events_history_reset_and_isolation(client):
    session = client.post("/api/sessions", json={"categories": []})
    assert session.status_code == 200
    assert "HttpOnly" in session.headers["set-cookie"]
    assert "goodnews_session" not in session.json()
    feed = client.get("/api/feed")
    assert feed.status_code == 200, feed.text
    result = feed.json()
    assert result["candidate_count"] == 500 and len(result["articles"]) == 20
    assert len({article["article_id"] for article in result["articles"]}) == 20
    assert result["articles"][0]["position"] == 1
    assert result["model_version"] and result["index_version"]
    article_id = result["articles"][0]["article_id"]
    base = {"impression_id": result["impression_id"], "article_id": article_id}
    exposure = {**base, "event_id": str(uuid4()), "event_type": "exposure"}
    assert client.post("/api/events", json=exposure).json()["status"] == "recorded"
    assert client.post("/api/events", json=exposure).json()["status"] == "duplicate"
    click = {**base, "event_id": str(uuid4()), "event_type": "click"}
    assert client.post("/api/events", json=click).json()["status"] == "recorded"
    assert client.get("/api/history").json()["articles"][0]["article_id"] == article_id
    assert client.post("/api/events", json={**base, "event_id": str(uuid4()),
                                                  "article_id": "N999999999", "event_type": "click"}).status_code == 403
    second = TestClient(client.app)
    assert second.get("/api/history").json()["count"] == 0
    assert second.post("/api/events", json={**base, "event_id": str(uuid4()), "event_type": "click"}).status_code == 403
    personalized = client.get("/api/feed?limit=10")
    assert personalized.status_code == 200 and len(personalized.json()["articles"]) == 10
    assert article_id not in [a["article_id"] for a in personalized.json()["articles"]]
    assert client.post("/api/preferences/reset").status_code == 200
    assert client.get("/api/history").json()["count"] == 0


def test_search_pagination_related_analytics_and_openapi(client):
    categories = client.get("/api/articles?page_size=2").json()
    assert len(categories["articles"]) == 2 and categories["total"] > 2
    first = categories["articles"][0]
    by_title = client.get("/api/articles", params={"q": first["title"][:20], "page_size": 2})
    assert by_title.status_code == 200 and by_title.json()["total"] >= 1
    by_category = client.get("/api/articles", params={"category": first["category"], "page": 2, "page_size": 2})
    assert by_category.status_code == 200
    detail = client.get(f"/api/articles/{first['article_id']}")
    assert detail.status_code == 200 and "related_articles" in detail.json()
    assert client.get("/api/articles/missing-id").status_code == 404
    analytics = client.get("/api/analytics").json()
    assert analytics["offline_full_test_logged"]["ranking"]
    assert analytics["offline_sampled_test_2048"]["ablations"]
    assert "confirmed_clicks" in analytics["live_interactions"]
    assert analytics["faiss_validation"]["latency"]
    assert analytics["validation_comparisons"]["ranking"]
    assert analytics["local_api_benchmark"]["samples"]["cold_start_feed"]["count"] == 30
    assert client.get("/api/popular?limit=6").json()["articles"]
    assert client.get("/api/session").json()["anonymous"] is True
    spec = client.get("/openapi.json").json()
    assert "/api/feed" in spec["paths"] and "/api/events" in spec["paths"] and "/api/popular" in spec["paths"]


def test_category_onboarding_uses_empty_history(client):
    category = client.get("/api/articles?page_size=1").json()["categories"][0]
    created = client.post("/api/sessions", json={"categories": [category]})
    assert created.status_code == 200 and created.json()["onboarding_categories"] == [category]
    result = client.get("/api/feed?limit=10")
    assert result.status_code == 200
    assert len(result.json()["articles"]) == 10
    assert all("no click history was used" in article["explanation"] for article in result.json()["articles"])


def test_missing_artifacts_fail_readiness(tmp_path):
    app = create_app(Settings(tmp_path, tmp_path / "empty.sqlite"))
    with TestClient(app) as client:
        assert client.get("/health").status_code == 503
        assert client.get("/api/feed").status_code == 503


def test_synthetic_demo_has_no_research_artifacts(tmp_path):
    app = create_app(Settings(tmp_path, tmp_path / "demo.sqlite", synthetic_demo=True))
    with TestClient(app) as demo:
        assert demo.get("/health/ready").json()["catalogue_size"] == 30
        assert demo.get("/health/live").json() == {"alive": True}
        session = demo.get("/api/session").json()
        assert session["historical_research_data"] is False
        feed = demo.get("/api/feed").json()
        assert feed["historical_research_data"] is False
        assert feed["candidate_count"] == 30 and len(feed["articles"]) == 20
        assert all(article["selected_by"] == "synthetic_rule" for article in feed["articles"])
        assert all(article["url"] is None for article in feed["articles"])
        first = feed["articles"][0]
        event = {"impression_id": feed["impression_id"], "article_id": first["article_id"],
                 "event_id": str(uuid4()), "event_type": "click"}
        assert demo.post("/api/events", json=event).json()["status"] == "recorded"
        assert demo.get("/api/history").json()["count"] == 1
        assert demo.get("/api/analytics").json()["offline_full_test_logged"]["ranking"] == []


def test_allowed_client_networks_are_validated(monkeypatch):
    monkeypatch.setenv("GOODNEWS_ALLOWED_CLIENT_CIDRS", "127.0.0.0/8,172.28.50.0/24")
    assert Settings.from_env().allowed_client_cidrs[-1] == "172.28.50.0/24"
    monkeypatch.setenv("GOODNEWS_ALLOWED_CLIENT_CIDRS", "not-a-network")
    with pytest.raises(ValueError):
        Settings.from_env()


def test_proxy_peer_allowlist_ignores_forwarded_headers(tmp_path):
    settings = Settings(tmp_path, tmp_path / "proxy.sqlite", synthetic_demo=True,
                        allowed_client_cidrs=("127.0.0.0/8", "172.28.51.0/24"))
    app = create_app(settings)
    with TestClient(app, client=("172.28.51.4", 12345)) as trusted:
        assert trusted.get("/health/ready").status_code == 200
    with TestClient(app, client=("172.28.52.4", 12345)) as outsider:
        assert outsider.get("/health/ready", headers={"X-Forwarded-For": "127.0.0.1"}).status_code == 403


def test_public_api_rate_limit_leaves_health_available(tmp_path):
    app = create_app(Settings(tmp_path, tmp_path / "rate.sqlite", synthetic_demo=True,
                              rate_limit_per_minute=2))
    with TestClient(app) as client:
        assert client.get("/api/session").status_code == 200
        assert client.get("/api/articles").status_code == 200
        assert client.get("/api/articles").status_code == 200
        response = client.get("/api/articles")
        assert response.status_code == 429
        assert response.headers["Retry-After"] == "60"
        assert client.get("/health/ready").status_code == 200
