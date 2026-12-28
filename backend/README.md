# GoodNews local research API

This service reads the frozen Phase 7 artifacts and historical MIND research catalogue. It does not fetch live news, retrain models, or use live events as offline training data. Keep it on a local machine. The default API accepts loopback clients; the Docker Compose configuration explicitly allows only its private proxy subnet and publishes no backend port.

## Start

From the repository root, install the project with its backend dependencies, then run:

```powershell
python -m pip install -e ".[backend]"
python -m uvicorn backend.app:app --host 127.0.0.1 --port 8000
```

Open `http://127.0.0.1:8000/docs` for the generated OpenAPI UI. `GET /health` returns 200 only when the frozen artifacts, feature schema, test catalogue index and SQLite store load successfully; it returns 503 if startup compatibility checks fail. Startup may take several seconds while the saved vectors and models load. The service uses the Phase 7 test-eligible historical catalogue, with a fixed historical reference timestamp for serving features. The server does not read original MIND user identities or test click labels.

Environment variables:

| Variable | Default | Purpose |
| --- | --- | --- |
| `GOODNEWS_ROOT` | Repository containing `backend/app.py` | Frozen artifacts and reports |
| `GOODNEWS_DB_PATH` | `data/processed/live/goodnews.sqlite` | Local live session and event database; relative to root |
| `SESSION_TTL_DAYS` | `30` | Rolling inactivity expiry, enforced by SQLite-backed API |
| `GOODNEWS_COOKIE_SECURE` | `false` | Set `true` when serving through local HTTPS; keep false for local HTTP |
| `GOODNEWS_CORS_ORIGINS` | `http://localhost:5173,http://127.0.0.1:5173` | Comma-separated browser origins; credentials allowed only for listed origins |
| `GOODNEWS_ALLOWED_CLIENT_CIDRS` | `127.0.0.0/8,::1/128` | Socket peer networks allowed to call the API; Compose adds its fixed internal proxy subnet |
| `GOODNEWS_SYNTHETIC_DEMO` | `false` | Fictional, rule-based catalogue with no MIND files or model loading |

The separate [synthetic Compose file](../compose.demo.yaml) mounts no research artifacts and returns `historical_research_data: false`; its version identifies deterministic rules rather than a trained model. The research [Compose file](../compose.yaml) mounts local licensed data read-only. See the [deployment guide](../docs/deployment.md).

The anonymous session token is a cryptographically random, HttpOnly, SameSite=Lax cookie. It is not returned in JSON. Each valid request renews its expiry, and `/api/feed` or `/api/articles` creates a new session when the cookie is missing or expired. `POST /api/sessions` deliberately starts a new session. Valid clicks update only the requesting session's local history. Feed article IDs are **returned candidates**, not confirmed exposures; send explicit events when the user actually sees or clicks them. No unseen article receives a negative label. SQLite stores local live interactions separately from the offline dataset. `POST /api/preferences/reset` clears saved clicks, category choices, impressions and events for that anonymous session. Expired rows are removed at startup and as sessions are created.

## Endpoints

| Method and path | Inputs | Response |
| --- | --- | --- |
| `POST /api/sessions` | JSON `{ "categories": ["sports"] }`, up to five existing categories; empty array allowed | Anonymous creation/expiry times and onboarding categories; session cookie |
| `GET /api/session` | Cookie optional | Current anonymous session metadata and onboarding categories; creates a session if missing or expired |
| `GET /api/feed?limit=20` | Cookie optional; `limit` is 10 or 20 | Unique impression UUID, 500-candidate budget, ordered article metadata, source flags, explanations, model/index version hashes |
| `GET /api/articles` | `q` title text, `category`, `page` starting at 1, `page_size` 1–100 | Matching historical research articles, total and available categories |
| `GET /api/popular?limit=6` | Cookie optional; limit 1–20 | Frozen training-period smoothed CTR popularity ordering, excluding saved clicks |
| `GET /api/articles/{article_id}` | Eligible article ID | Article metadata and up to five related articles by frozen TF-IDF cosine similarity |
| `POST /api/events` | JSON UUID `event_id`, UUID `impression_id`, returned `article_id`, `event_type` `exposure` or `click`; valid cookie required | `recorded` or `duplicate`, current history length and expiry |
| `GET /api/history` | Cookie optional | Saved clicked articles for current anonymous session |
| `POST /api/preferences/reset` | Cookie optional | Cleared session history and categories |
| `GET /api/analytics` | None | Explicitly separated full logged-test metrics, 2,048-impression sampled metrics, validation comparisons, FAISS benchmarks, local API benchmark and actual live counts |
| `GET /health` | None | Readiness, catalogue size and versions |
| `GET /health/live` | None | Process liveness independent of model readiness |
| `GET /health/ready` | None | Explicit readiness alias for `/health` |

Validation errors return 422; missing articles return 404; invalid or expired event sessions return 401; events for another session or unreturned articles return 403; conflicting event IDs return 409; unavailable frozen artifacts return 503. Unexpected errors return a sanitized 500. Responses include historical titles, abstracts when present, categories, subcategories and URLs only when present in the local dataset. LambdaMART scores are used for ordering and are never described as click probabilities.

Example PowerShell requests (reuse the cookie jar):

```powershell
$base = 'http://127.0.0.1:8000'
$session = New-Object Microsoft.PowerShell.Commands.WebRequestSession
Invoke-RestMethod "$base/api/sessions" -Method Post -WebSession $session -ContentType 'application/json' -Body '{"categories":[]}'
$feed = Invoke-RestMethod "$base/api/feed?limit=20" -WebSession $session
$feed.articles[0] | Select-Object article_id,title,category,position,retrieval_sources,explanation
$event = @{ event_id = [guid]::NewGuid().ToString(); impression_id = $feed.impression_id; article_id = $feed.articles[0].article_id; event_type = 'click' } | ConvertTo-Json
Invoke-RestMethod "$base/api/events" -Method Post -WebSession $session -ContentType 'application/json' -Body $event
Invoke-RestMethod "$base/api/history" -WebSession $session
```

Representative response shapes (IDs and article values vary with the local catalogue):

```json
{"impression_id":"00000000-0000-0000-0000-000000000001","candidate_count":500,"articles":[{"article_id":"N123","title":"Historical title","abstract":null,"category":"news","subcategory":"world","url":null,"position":1,"selected_by":"popularity","retrieval_sources":["popularity"],"explanation":"Ranked from historical research articles without a saved click history."}],"model_version":"<artifact-hash-prefix>","index_version":"<index-hash-prefix>","historical_research_data":true,"expires_at":"<UTC timestamp>"}
{"status":"recorded","event_type":"click","history_length":1,"expires_at":"<UTC timestamp>"}
```

The feed example abbreviates the 20 article array. Values such as `N123` and the title above are placeholders illustrating the schema, not article content from the dataset. The `selected_by` field identifies the retrieval quota that selected the article; `retrieval_sources` lists source membership, which may include more than one source.

Run tests and the local API benchmark:

```powershell
python -m pytest -q
python scripts/benchmark_backend.py
```
