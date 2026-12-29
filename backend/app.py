"""Loopback-only FastAPI service for the frozen GoodNews research pipeline."""
from __future__ import annotations

import csv
import json
import logging
import os
import re
import threading
from collections import deque
from ipaddress import ip_address, ip_network
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from time import monotonic, perf_counter
from uuid import uuid4

from fastapi import FastAPI, HTTPException, Query, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from backend.schemas import (ArticleDetail, ArticleListResponse, EventRequest, EventResponse,
                             FeedArticle, FeedResponse, HealthResponse, HistoryResponse,
                             ResetResponse, SessionCreate, SessionResponse)
from backend.storage import SessionStore

LOGGER = logging.getLogger("goodnews.api")


@dataclass(frozen=True)
class Settings:
    root: Path
    db_path: Path
    ttl_days: int = 30
    cookie_secure: bool = False
    cookie_name: str = "goodnews_session"
    cors_origins: tuple[str, ...] = ("http://localhost:5173", "http://127.0.0.1:5173")
    allowed_client_cidrs: tuple[str, ...] = ("127.0.0.0/8", "::1/128")
    synthetic_demo: bool = False
    database_url: str | None = None
    rate_limit_per_minute: int = 0

    @classmethod
    def from_env(cls):
        root = Path(os.getenv("GOODNEWS_ROOT", Path(__file__).resolve().parents[1])).resolve()
        db = Path(os.getenv("GOODNEWS_DB_PATH", "data/processed/live/goodnews.sqlite"))
        if not db.is_absolute():
            db = root / db
        ttl = int(os.getenv("SESSION_TTL_DAYS", "30"))
        if ttl <= 0:
            raise ValueError("SESSION_TTL_DAYS must be positive")
        rate_limit = int(os.getenv("GOODNEWS_RATE_LIMIT_PER_MINUTE", "0"))
        if rate_limit < 0:
            raise ValueError("GOODNEWS_RATE_LIMIT_PER_MINUTE must be nonnegative")
        origins = tuple(value.strip() for value in os.getenv("GOODNEWS_CORS_ORIGINS",
            "http://localhost:5173,http://127.0.0.1:5173").split(",") if value.strip())
        cidrs = tuple(value.strip() for value in os.getenv("GOODNEWS_ALLOWED_CLIENT_CIDRS",
            "127.0.0.0/8,::1/128").split(",") if value.strip())
        if not cidrs:
            raise ValueError("GOODNEWS_ALLOWED_CLIENT_CIDRS must contain at least one network")
        for cidr in cidrs:
            ip_network(cidr, strict=False)
        return cls(root, db, ttl, os.getenv("GOODNEWS_COOKIE_SECURE", "false").lower() in ("1", "true", "yes"),
                   cors_origins=origins, allowed_client_cidrs=cidrs,
                   synthetic_demo=os.getenv("GOODNEWS_SYNTHETIC_DEMO", "false").lower() in ("1", "true", "yes"),
                   database_url=os.getenv("DATABASE_URL"), rate_limit_per_minute=rate_limit)


def _utc(epoch):
    return datetime.fromtimestamp(epoch, timezone.utc)


def _read_csv(path):
    with path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    def typed(value):
        if value == "":
            return None
        if re.fullmatch(r"-?\d+", value):
            return int(value)
        if re.fullmatch(r"-?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?", value):
            return float(value)
        return value
    return [{key: typed(value) for key, value in row.items()} for row in rows]


def _load_frozen(settings):
    from backend.catalogue import ArticleCatalogue
    from pulserank.faiss_index import sha256
    from pulserank.final_catalogue import load_components
    from pulserank.lambdamart_ranker import LambdaMARTRanker
    from pulserank.ranking_features import HistoricalState, RankingFeatureBuilder
    from pulserank.reranking import FeedReranker, FinalFeedService, RerankConfig
    root = settings.root
    bundle_manifest = root / "bundle_manifest.json"
    if bundle_manifest.exists():
        bundle = json.loads(bundle_manifest.read_text(encoding="utf-8"))
        for entry in bundle["files"]:
            path = (root / entry["path"]).resolve()
            if not path.is_relative_to(root) or path.stat().st_size != entry["bytes"] or sha256(path) != entry["sha256"]:
                raise ValueError(f"private inference bundle checksum differs: {entry['path']}")
    manifest = json.loads((root / "reports/final/frozen_configuration.json").read_text(encoding="utf-8"))
    selected = manifest["selected"]
    if (selected["popularity"]["scorer"], selected["content"]["text_weight"],
        selected["faiss"]["kind"], selected["allocation"], selected["candidate_budget"],
        selected["ranker"], selected["mmr_lambda"], selected["feed_sizes"]) != (
        "smoothed_ctr", .75, "FlatIP", {"popularity": 70, "content": 20, "neural": 10},
        500, "lambdamart", .85, [10, 20]):
        raise ValueError("frozen model configuration is incompatible with Phase 8")
    for key in ("popularity", "content_vocabulary", "content_vectors", "content_categories",
                "svd", "two_tower_checkpoint", "lambdamart", "ranking_schema", "test_eligibility"):
        entry = manifest["files_sha256"][key]
        if sha256(root / entry["path"]) != entry["sha256"]:
            raise ValueError(f"frozen artifact checksum differs: {key}")
    index_meta = json.loads((root / "artifacts/final/test_catalogue/metadata.json").read_text())
    if index_meta["checkpoint_sha256"] != manifest["files_sha256"]["two_tower_checkpoint"]["sha256"] or index_meta["eligible_articles"] != 51282:
        raise ValueError("test FlatIP catalogue is incompatible with frozen checkpoint")
    if (root / "artifacts/final/test_catalogue/index.faiss").stat().st_size != index_meta["index_bytes"]:
        raise ValueError("test FlatIP index size differs from prepared metadata")
    multi, article_store = load_components(project_root=root)
    builder = RankingFeatureBuilder(article_store, HistoricalState.load(root / "artifacts/ranking"))
    ranker = LambdaMARTRanker.load(root / "artifacts/ranking/lambdamart", root / "data/processed/ranking/feature_schema.json")
    service = FinalFeedService(multi, builder, ranker, FeedReranker(RerankConfig("mmr", .85)), article_store)
    catalogue = ArticleCatalogue(root / "data/processed/train/news.parquet", multi.eligible, article_store)
    split = json.loads((root / "data/processed/temporal/split_metadata.json").read_text())
    reference = datetime.fromisoformat(split["test_cutoff_first_impression"])
    analytics = {"retrieval_metrics": _read_csv(root / "reports/final/retrieval_metrics_sample.csv"),
                 "ranking_comparisons": _read_csv(root / "reports/final/logged_ranking_metrics.csv"),
                 "reranking_tradeoffs": _read_csv(root / "reports/final/logged_reranking_metrics.csv"),
                 "ablation_results": _read_csv(root / "reports/final/ablation_feed_metrics.csv"),
                 "retrieval_validation_vs_test": _read_csv(root / "reports/final/retrieval_validation_vs_test.csv"),
                 "ranking_validation_vs_test": _read_csv(root / "reports/final/ranking_validation_vs_test.csv"),
                 "reranking_validation_vs_test": _read_csv(root / "reports/final/reranking_validation_vs_test.csv"),
                 "validation_mmr_tradeoffs": _read_csv(root / "reports/reranking/logged_validation_metrics.csv"),
                 "faiss_latency": _read_csv(root / "reports/faiss/latency.csv"),
                 "faiss_ann_overlap": _read_csv(root / "reports/faiss/ann_recall.csv"),
                 "faiss_index_memory": json.loads((root / "reports/faiss/index_memory.json").read_text()),
                 "measured_latency": json.loads((root / "reports/final/latency.json").read_text()),
                 "dataset": json.loads((root / "reports/final/test_eligibility_full.json").read_text())}
    api_benchmark = root / "reports/backend/api_latency.json"
    analytics["local_api_benchmark"] = json.loads(api_benchmark.read_text()) if api_benchmark.exists() else None
    versions = {"model": manifest["files_sha256"]["lambdamart"]["sha256"][:16],
                "index": sha256(root / "artifacts/final/test_catalogue/index.faiss")[:16]}
    return service, catalogue, reference, analytics, versions


def create_app(settings: Settings | None = None):
    settings = settings or Settings.from_env()

    @asynccontextmanager
    async def lifespan(app):
        app.state.ready = False
        app.state.error = None
        app.state.model_lock = threading.RLock()
        try:
            if settings.database_url:
                from backend.postgres_storage import PostgresSessionStore
                app.state.store = PostgresSessionStore(settings.database_url, settings.ttl_days)
            else:
                app.state.store = SessionStore(settings.db_path, settings.ttl_days)
            app.state.store.cleanup_expired()
            if settings.synthetic_demo:
                from backend.synthetic import load_synthetic
                service, catalogue, reference, analytics, versions = load_synthetic()
            else:
                service, catalogue, reference, analytics, versions = _load_frozen(settings)
            app.state.service = service
            app.state.catalogue = catalogue
            app.state.reference = reference
            app.state.analytics = analytics
            app.state.versions = versions
            app.state.ready = True
            LOGGER.info(json.dumps({"event": "startup", "ready": True, "catalogue_size": len(catalogue.articles)}))
        except Exception as exc:
            app.state.error = str(exc)
            LOGGER.exception("frozen artifacts unavailable")
        yield
        store = getattr(app.state, "store", None)
        if store is not None and hasattr(store, "close"):
            store.close()

    app = FastAPI(title="GoodNews Synthetic Demo API" if settings.synthetic_demo else "GoodNews Historical Research API",
                  version="1.0.0", description=("Fictional articles and deterministic rules; no research dataset or trained models."
                  if settings.synthetic_demo else "Local research news catalogue and frozen recommendation models. Not live news."),
                  lifespan=lifespan)
    app.add_middleware(CORSMiddleware, allow_origins=list(settings.cors_origins),
                       allow_credentials=True, allow_methods=["GET", "POST"], allow_headers=["Content-Type"])
    rate_lock = threading.Lock()
    rate_windows: dict[str, deque[float]] = {}

    @app.middleware("http")
    async def local_and_log(request: Request, call_next):
        host = request.client.host if request.client else ""
        try:
            allowed = host == "testclient" or any(ip_address(host) in ip_network(cidr, strict=False)
                                                   for cidr in settings.allowed_client_cidrs)
        except ValueError:
            allowed = False
        if not allowed:
            return JSONResponse(status_code=403, content={"detail": "local access only"})
        if settings.rate_limit_per_minute and request.url.path.startswith("/api/"):
            identity = host + ":" + request.cookies.get(settings.cookie_name, "")
            now = monotonic()
            with rate_lock:
                if len(rate_windows) > 10_000:
                    rate_windows.clear()
                window = rate_windows.setdefault(identity, deque())
                while window and window[0] <= now - 60:
                    window.popleft()
                if len(window) >= settings.rate_limit_per_minute:
                    return JSONResponse(status_code=429, content={"detail": "request rate limit exceeded"},
                                        headers={"Retry-After": "60"})
                window.append(now)
        tick = perf_counter()
        try:
            response = await call_next(request)
        except Exception:
            LOGGER.exception(json.dumps({"event": "request_error", "method": request.method,
                                         "path": request.url.path, "duration_ms": round((perf_counter()-tick)*1000, 3)}))
            response = JSONResponse(status_code=500, content={"detail": "internal service error"})
        LOGGER.info(json.dumps({"event": "request", "method": request.method, "path": request.url.path,
                                "status": response.status_code, "duration_ms": round((perf_counter()-tick)*1000, 3)}))
        return response

    def ready(request: Request):
        if not getattr(request.app.state, "ready", False):
            raise HTTPException(503, "frozen artifacts unavailable")
        return request.app.state

    def set_cookie(response: Response, session):
        response.set_cookie(settings.cookie_name, session["id"], max_age=settings.ttl_days*86400,
                            httponly=True, secure=settings.cookie_secure, samesite="lax", path="/")

    def ensure(request: Request, response: Response):
        state = ready(request)
        session, _ = state.store.resolve(request.cookies.get(settings.cookie_name), create_missing=True, touch=True)
        set_cookie(response, session)
        return session

    def record_list_impression(state, session, items):
        if not items:
            return None
        impression_id = uuid4()
        state.store.record_impression(session["id"], str(impression_id), [item["article_id"] for item in items])
        return impression_id

    @app.get("/health", response_model=HealthResponse, tags=["operations"])
    def health(request: Request, response: Response):
        state = request.app.state
        if not getattr(state, "ready", False):
            response.status_code = 503
            return HealthResponse(ready=False)
        return HealthResponse(ready=True, catalogue_size=len(state.catalogue.articles),
                              model_version=state.versions["model"], index_version=state.versions["index"])

    @app.get("/health/live", tags=["operations"])
    def live():
        return {"alive": True}

    @app.get("/health/ready", response_model=HealthResponse, tags=["operations"])
    def readiness(request: Request, response: Response):
        return health(request, response)

    @app.post("/api/sessions", response_model=SessionResponse, tags=["sessions"])
    def create_session(body: SessionCreate, request: Request, response: Response):
        state = ready(request)
        names = {name.casefold(): name for name in state.catalogue.categories}
        if any(value.casefold() not in names for value in body.categories):
            raise HTTPException(422, "unknown onboarding category")
        categories = [names[value.casefold()] for value in body.categories]
        session = state.store.create(categories)
        set_cookie(response, session)
        return SessionResponse(created_at=_utc(session["created_at"]), expires_at=_utc(session["expires_at"]),
                               onboarding_categories=categories, historical_research_data=not settings.synthetic_demo)

    @app.get("/api/session", response_model=SessionResponse, tags=["sessions"])
    def current_session(request: Request, response: Response):
        session = ensure(request, response)
        return SessionResponse(created_at=_utc(session["created_at"]), expires_at=_utc(session["expires_at"]),
                               onboarding_categories=json.loads(session["categories_json"]),
                               historical_research_data=not settings.synthetic_demo)

    @app.get("/api/feed", response_model=FeedResponse, tags=["recommendations"])
    def feed(request: Request, response: Response, limit: int = Query(default=20, ge=10, le=20)):
        state = ready(request)
        if limit not in (10, 20):
            raise HTTPException(422, "limit must be 10 or 20")
        session = ensure(request, response)
        history = [row["article_id"] for row in state.store.history(session["id"])]
        preferences = json.loads(session["categories_json"]) if not history else []
        with state.model_lock:
            rows, diagnostics = state.service.recommend(history, state.reference, feed_size=limit,
                candidate_count=500, allocation=(70, 20, 10), preferred_categories=preferences)
        if len(rows) != limit or diagnostics["unfilled_slots"]:
            raise HTTPException(503, "recommender could not fill the feed")
        impression_id = uuid4()
        try:
            state.store.record_impression(session["id"], str(impression_id), [row["article_id"] for row in rows])
        except PermissionError:
            raise HTTPException(401, "session expired during feed generation")
        articles = []
        for row in rows:
            item = state.catalogue.get(row["article_id"])
            sources = [name for name, present in row["source_flags"].items() if present]
            if settings.synthetic_demo:
                explanation = ("Fictional article ordered by deterministic category rules based on your saved clicks."
                               if history else "Fictional article ordered by deterministic category rules; no trained model was used.")
            elif preferences:
                explanation = ("Matches a category you selected; no click history was used."
                               if item["category"] in preferences else
                               "Included after available matches to your selected categories; no click history was used.")
            elif history:
                explanation = "Ranked using your saved clicks and frozen historical research features."
            else:
                explanation = "Ranked from historical research articles without a saved click history."
            articles.append(FeedArticle(**item, position=row["feed_position"], selected_by=row["selected_by"],
                                        retrieval_sources=sources, explanation=explanation))
        return FeedResponse(impression_id=impression_id, articles=articles,
                            candidate_count=len(state.catalogue.articles) if settings.synthetic_demo else 500,
                            model_version=state.versions["model"], index_version=state.versions["index"],
                            expires_at=_utc(session["expires_at"]), historical_research_data=not settings.synthetic_demo)

    @app.get("/api/articles", response_model=ArticleListResponse, tags=["articles"])
    def list_articles(request: Request, response: Response, q: str | None = Query(None, max_length=120),
                      category: str | None = Query(None, max_length=80),
                      page: int = Query(1, ge=1), page_size: int = Query(20, ge=1, le=100),
                      track_impression: bool = Query(True)):
        state = ready(request)
        session = ensure(request, response)
        items, total = state.catalogue.search(query=q, category=category, page=page, page_size=page_size)
        impression_id = record_list_impression(state, session, items) if track_impression else None
        return ArticleListResponse(impression_id=impression_id, articles=items, page=page, page_size=page_size,
                                   total=total, categories=state.catalogue.categories,
                                   historical_research_data=not settings.synthetic_demo)

    @app.get("/api/popular", response_model=ArticleListResponse, tags=["articles"])
    def popular_articles(request: Request, response: Response, limit: int = Query(6, ge=1, le=20)):
        state = ready(request)
        session = ensure(request, response)
        history = [row["article_id"] for row in state.store.history(session["id"])]
        ids = state.service.retriever.popularity.recommend_ids(history, limit)
        items = [state.catalogue.get(nid) for nid in ids]
        impression_id = record_list_impression(state, session, items)
        return ArticleListResponse(impression_id=impression_id, articles=items,
                                   page=1, page_size=limit, total=len(items),
                                   categories=state.catalogue.categories,
                                   historical_research_data=not settings.synthetic_demo)

    @app.get("/api/articles/{article_id}", response_model=ArticleDetail, tags=["articles"])
    def article_detail(article_id: str, request: Request, response: Response):
        state = ready(request)
        session = ensure(request, response)
        item = state.catalogue.get(article_id)
        if item is None:
            raise HTTPException(404, "article not found in historical research catalogue")
        related = state.catalogue.related(article_id)
        impression_id = record_list_impression(state, session, related)
        return ArticleDetail(**item, impression_id=impression_id, related_articles=related,
                             historical_research_data=not settings.synthetic_demo)

    @app.post("/api/events", response_model=EventResponse, tags=["feedback"])
    def event(body: EventRequest, request: Request, response: Response):
        state = ready(request)
        token = request.cookies.get(settings.cookie_name)
        session, _ = state.store.resolve(token, create_missing=False, touch=False)
        if session is None:
            raise HTTPException(401, "session missing or expired")
        try:
            result = state.store.record_event(token, str(body.event_id), str(body.impression_id),
                                              body.article_id, body.event_type.value)
        except PermissionError as exc:
            raise HTTPException(403, str(exc))
        except ValueError as exc:
            raise HTTPException(409, str(exc))
        session, _ = state.store.resolve(token, create_missing=False, touch=True)
        set_cookie(response, session)
        return EventResponse(status=result, event_type=body.event_type, history_length=len(state.store.history(token)),
                             expires_at=_utc(session["expires_at"]))

    @app.get("/api/history", response_model=HistoryResponse, tags=["sessions"])
    def history(request: Request, response: Response):
        state = ready(request)
        session = ensure(request, response)
        rows = state.store.history(session["id"])
        articles = [state.catalogue.get(row["article_id"]) for row in rows]
        articles = [row for row in articles if row is not None]
        return HistoryResponse(articles=articles, count=len(articles), expires_at=_utc(session["expires_at"]))

    @app.post("/api/preferences/reset", response_model=ResetResponse, tags=["sessions"])
    def reset(request: Request, response: Response):
        state = ready(request)
        session = ensure(request, response)
        state.store.reset(session["id"])
        current = state.store.get(session["id"])
        set_cookie(response, current)
        return ResetResponse(expires_at=_utc(current["expires_at"]))

    @app.get("/api/analytics", tags=["analytics"])
    def analytics(request: Request):
        state = ready(request)
        return {"offline_full_test_logged": {"ranking": state.analytics["ranking_comparisons"],
                                              "reranking": state.analytics["reranking_tradeoffs"],
                                              "dataset": state.analytics["dataset"]},
                "offline_sampled_test_2048": {"retrieval": state.analytics["retrieval_metrics"],
                                              "ablations": state.analytics["ablation_results"],
                                              "latency": state.analytics["measured_latency"]},
                "live_interactions": state.store.live_counts(),
                "local_api_benchmark": state.analytics["local_api_benchmark"],
                "validation_comparisons": {"retrieval": state.analytics["retrieval_validation_vs_test"],
                                           "ranking": state.analytics["ranking_validation_vs_test"],
                                           "reranking": state.analytics["reranking_validation_vs_test"],
                                           "mmr_tradeoffs": state.analytics["validation_mmr_tradeoffs"]},
                "faiss_validation": {"latency": state.analytics["faiss_latency"],
                                      "ann_overlap": state.analytics["faiss_ann_overlap"],
                                      "index_memory": state.analytics["faiss_index_memory"]},
                "catalogue": ("synthetic fictional demonstration; no trained model or research content"
                              if settings.synthetic_demo else "historical research news; not live news"),
                "versions": state.versions}

    frontend_dir = os.getenv("GOODNEWS_FRONTEND_DIR")
    if frontend_dir:
        frontend_path = Path(frontend_dir).resolve()
        app.mount("/assets", StaticFiles(directory=frontend_path / "assets"), name="assets")

        @app.get("/{path:path}", include_in_schema=False)
        def frontend(path: str):
            if path.startswith(("api/", "health", "docs", "openapi.json")):
                raise HTTPException(404)
            return FileResponse(frontend_path / "index.html")

    return app


app = create_app()
