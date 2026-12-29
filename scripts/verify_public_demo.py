"""Read/write smoke test of the public fictional demo with disposable sessions."""
from __future__ import annotations

import sys
from uuid import uuid4

import requests


def main(base: str) -> None:
    base = base.rstrip("/")
    first, second = requests.Session(), requests.Session()

    def get(client: requests.Session, path: str) -> dict:
        response = client.get(base + path, timeout=90)
        response.raise_for_status()
        return response.json()

    def post(client: requests.Session, path: str, payload: dict | None = None) -> dict:
        response = client.post(base + path, json=payload or {}, timeout=90)
        response.raise_for_status()
        return response.json()

    page = first.get(base + "/", timeout=90)
    page.raise_for_status()
    assert "GoodNews" in page.text
    assert get(first, "/health/ready")["ready"] is True
    initial = get(first, "/api/feed")
    assert len(initial["articles"]) == 20
    assert initial["historical_research_data"] is False
    assert initial["model_version"] == "synthetic-rules-v1"
    assert first.cookies.get("goodnews_session")
    assert get(second, "/api/history")["count"] == 0
    assert first.cookies.get("goodnews_session") != second.cookies.get("goodnews_session")

    categories = get(first, "/api/articles")["categories"]
    chosen = "Travel" if "Travel" in categories else categories[-1]
    post(first, "/api/sessions", {"categories": [chosen]})
    preferred = get(first, "/api/feed")
    assert preferred["articles"][0]["category"] == chosen
    clicked = next(article for article in preferred["articles"] if article["category"] == chosen)
    event = {"impression_id": preferred["impression_id"], "article_id": clicked["article_id"],
             "event_type": "click", "event_id": str(uuid4())}
    assert post(first, "/api/events", event)["status"] == "recorded"
    assert get(first, "/api/history")["count"] == 1
    assert get(second, "/api/history")["count"] == 0
    personalized = get(first, "/api/feed")
    assert clicked["article_id"] not in [item["article_id"] for item in personalized["articles"]]
    assert personalized["articles"][0]["category"] == chosen
    assert get(first, "/api/session")["onboarding_categories"] == [chosen]
    assert get(first, "/api/analytics")["catalogue"].startswith("synthetic")
    post(first, "/api/preferences/reset")
    assert get(first, "/api/history")["count"] == 0
    assert get(first, "/api/session")["onboarding_categories"] == []
    print("PASS public page, readiness, 20-item feed, onboarding, click, personalization, isolation, analytics, reset")


if __name__ == "__main__":
    main(sys.argv[1])
