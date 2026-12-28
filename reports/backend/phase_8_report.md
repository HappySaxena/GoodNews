# Phase 8: local FastAPI backend

## Frozen serving path

The backend loads the existing Phase 7 artifacts once during FastAPI startup. It validates the frozen configuration and SHA-256 hashes for the popularity, content, SVD, two-tower checkpoint, LambdaMART, ranking schema and test eligibility artifacts, plus FlatIP catalogue compatibility. Startup fails readiness if an artifact is absent or incompatible; it never rebuilds or refits one. The ready feed path uses 70% popularity, 20% weighted content, 10% neural retrieval from the 51,282-article historical test-eligible catalogue, K=500, saved LambdaMART and MMR lambda 0.85. Feeds return 20 by default or 10 on request. Historical train feedback statistics remain frozen. A fixed historical reference timestamp from the Phase 7 split metadata supplies serving-only age features; current wall-clock dates do not distort the 2019 research features. The reserved test labels and historical MIND user identities are not loaded by this service.

The backend is deliberately local: documented startup binds to `127.0.0.1`, middleware rejects non-loopback clients, CORS allows configured local origins, and the service has not been deployed. Dataset and model files remain local. The catalogue is historical research news, not live news. No React frontend was created.

## Sessions and feedback

SQLite holds anonymous sessions, click histories, returned impressions/articles, and confirmed exposure/click events in separate tables under `data/processed/live/` by default. Session IDs use 32 cryptographically random bytes encoded as URL-safe tokens and are sent only in HttpOnly, SameSite=Lax cookies. `GOODNEWS_COOKIE_SECURE=true` enables Secure cookies for local HTTPS; local HTTP defaults to false. Session creation, last activity and expiry times are persisted. Valid session activity renews the rolling `SESSION_TTL_DAYS=30` inactivity limit, and the backend rejects expired tokens even if a browser retains the cookie. Missing or expired feed cookies create a new anonymous session. Cleanup runs at startup and on session creation; reset clears that session's histories, category choices, impressions and events.

Each feed gets a UUID impression and logs its 10 or 20 returned IDs. This does not claim a browser exposure. Explicit `exposure` and `click` events require the session cookie, that impression, and an article actually returned to that same session. Event UUIDs and the session/impression/article/type combination are idempotent; conflicting reuse of a UUID is rejected. A valid click updates that session's local history and excludes the clicked article from later retrieval. Live counts are separated from offline metrics and are never used to retrain the frozen model. Unseen articles are not labeled negative. Optional onboarding categories affect only empty-history feed ordering among the same frozen retrieved candidates.

## API and discovery

Validated Pydantic schemas and generated OpenAPI cover `POST /api/sessions`, `GET /api/feed`, `GET /api/articles`, `GET /api/articles/{article_id}`, `POST /api/events`, `GET /api/history`, `POST /api/preferences/reset`, `GET /api/analytics`, and `GET /health`. Feed articles include available title, abstract, category, subcategory and URL, selected retrieval quota, source membership, position, a history/category-aware explanation, and short model/index SHA-256 versions. They do not expose raw LambdaMART scores as probabilities. Article search uses title or category, page/page_size, and local TF-IDF cosine similarity for related articles. Missing abstracts and URLs remain null; no article content is scraped or invented. [The backend guide](../../backend/README.md) documents every contract, environment variable, startup command and request/response example.

Analytics read actual saved Phase 7 reports at startup. The response explicitly separates all **73,152 logged test impression** ranking/re-ranking results from the predefined **2,048-impression** retrieval, ablation and latency sample, and from newly recorded live event counts. No online CTR effect is claimed.

## Observed API performance

The [benchmark](api_latency.json) used 30 sequential warm in-process `TestClient` calls per endpoint with the actual frozen models. Requests include API routing, SQLite and JSON serialization. They exclude process startup, artifact loading and network transit, so these are not browser or deployed-service latency guarantees. Hardware: Intel Family 6 Model 154, 8 physical/12 logical CPUs, 16.87 GB RAM; sampled process RSS after benchmark was **799.4 MB**.

| Request | p50 ms | p95 ms | p99 ms |
| --- | ---: | ---: | ---: |
| Empty-history feed | 56.358 | 77.953 | 141.916 |
| One-click history feed | 73.300 | 78.036 | 78.790 |
| Article search | 21.256 | 28.843 | 32.650 |
| Analytics | 8.721 | 10.742 | 11.870 |

Feed scoring is guarded by a shared model lock; SQLite uses WAL and short per-operation connections with transactional writes. Structured request logs record method, path, status and wall-clock duration without cookie values. Unexpected errors are logged and return a sanitized 500. Missing artifacts return 503 via readiness and dependent endpoints.

## Validation and limits

The full suite passed **75 tests** (the prior Phase 7 suite had 68; seven Phase 8 tests were added), with two environment dependency warnings and no skips. Phase 8 storage tests cover persistence across store instances, expiry/renewal, isolation, idempotence, reset and concurrent writes. Integration tests load the actual saved models and execute cold-start and click-history feeds through retrieve → feature construction → LambdaMART → MMR, then check feedback ownership, search, pagination, related articles, onboarding, analytics, OpenAPI and unavailable-artifact readiness. No model was retrained, no retrieval model was changed, and no public deployment or frontend was made.

The local SQLite database is intended for a single-machine research service. This backend does not provide user accounts, distributed event ingestion, production authentication, or online model updates. The historical MIND catalogue has observation-based availability, not a live publication feed. Offline clicked-item metrics remain judgments from logged research impressions; live counts are measured events, not evidence of recommendation quality.
