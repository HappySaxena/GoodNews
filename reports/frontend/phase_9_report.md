# Phase 9: GoodNews React frontend

## Scope and implementation

GoodNews — **Personalized Neural News Discovery** — now has a local React, Vite and TypeScript website with the tagline **Discover what matters to you.** An original editorial layout uses serif headlines, a restrained terracotta/evergreen palette, generous spacing and CSS category artwork when no permitted image exists. It supports light and dark themes, reduced-motion settings, responsive navigation and 390px mobile layouts. No external news content is scraped or fabricated. The page header and footer identify the catalogue as historical MIND research news, not live coverage.

The site calls actual FastAPI endpoints using cookie credentials and validates response shapes with Zod. The backend was extended with `GET /api/session` to restore anonymous session metadata and `GET /api/popular` for frozen training-period smoothed-CTR popularity, plus saved validation and FAISS tables in `/api/analytics`. This exposes existing data only; no retrieval, ranking, re-ranking or neural model was retrained or changed. The API still loads frozen artifacts once at startup. The frontend uses `VITE_API_BASE_URL`, defaulting to `http://127.0.0.1:8000`, and starts from `http://127.0.0.1:5173` to keep the HttpOnly SameSite cookie on the same site.

The For You page uses the existing 70/20/10, K=500, LambdaMART, MMR 0.85 feed and offers refresh, category onboarding, search and real popularity results. Discover supports title/category queries and pagination. Article pages show available metadata, original links when present and frozen-text related articles. History shows confirmed clicks and reset controls. Loading skeletons, empty states, retry controls and failure messages cover all major pages. A stale impression event after session expiry prompts a new anonymous session and feed; it is never relabeled as a valid click on the new session.

Feed responses record returned article IDs, which the UI does not call confirmed exposures. `IntersectionObserver` sends an exposure only when a feed card is at least 50% visible. Feed-card clicks include the exact impression/article pair and a random event UUID. A per-impression browser set avoids repeated sends, and the SQLite backend independently enforces idempotency and session ownership. Search and related-article links have no feed impression, so they do not invent click labels. Valid clicks shape later feeds through the existing local session history. No login or historical MIND user identity is shown.

## Insights data provenance

The Insights page reads the actual saved backend analytics response. It charts sampled-test all-positive Recall@K and catalogue coverage; full logged-test NDCG, MRR and group AUC; FlatIP/HNSW validation latency and neighbor overlap; validation MMR relevance/diversity choices; fixed-sample generated-feed ablations; ranking and retrieval validation versus held-out test; and directly measured p50/p95/p99 complete-pipeline latency. Its architecture steps explain the frozen configuration. Labels distinguish **73,152 full logged-test impressions**, the **2,048-impression fixed retrieval/feed test sample**, **31,393 validation impressions**, and newly collected local live interactions. The dashboard explicitly reports that weighted content beat the frozen multi-source retrieval allocation on held-out Recall@500, that pointwise LightGBM beat the frozen LambdaMART on test NDCG@10, and that MMR lost some test NDCG while increasing text diversity. None was used to retune the frozen policy. Raw LambdaMART scores are never presented as calibrated probabilities.

## Verification

- `npm run lint`: passed.
- `npm run test`: **4 tests passed** for response validation, scoped analytics and attributed event requests.
- `npm run build`: passed; route splitting produced a **315.36 kB** initial JavaScript chunk and a **452.92 kB** lazy Insights chunk before gzip. Rollup reported only removable comment-annotation notices from Zod 4.
- `npm audit`: **0 vulnerabilities** after updating advised React Router, Zod, Vitest and jsdom dependencies.
- `python -m pytest -q`: **75 passed**, two pre-existing dependency warnings, no skips. Phase 9 extended existing backend integration coverage for session, popularity and analytics routes.
- Actual local Chrome integration against running FastAPI and Vite with a separate `phase9_browser.sqlite` event database: passed cold-start 20-article feed, category onboarding, visible exposure, impression-attributed click, history-aware feed excluding the clicked article, cookie persistence after reload, reset, title search, category pagination, interactive Insights, dark theme and 390px mobile layouts. The run observed **2 exposure requests and 1 click request**; it verified that returned articles alone did not increment confirmed exposures. The home and Insights pages each had **390px scroll width in a 390px viewport**, with no horizontal overflow. No browser page errors or API 5xx responses were observed. [Machine-readable browser result](browser_verification.json).

Eight screenshots were captured locally under `reports/frontend/`: `phase_9_onboarding_desktop.png`, `phase_9_home_desktop.png`, `phase_9_article_desktop.png`, `phase_9_discover_desktop.png`, `phase_9_insights_desktop.png`, `phase_9_insights_dark.png`, `phase_9_home_mobile.png`, and `phase_9_insights_mobile.png`. Screenshots containing historical article metadata remain local and are excluded from version control to avoid distributing restricted dataset content.

## Limits

This is a local research interface, not a production deployment or live news service. Exposure is a browser visibility signal, not proof of reading; browser interruption or network failure can prevent an event from reaching SQLite. Only exposed research clicks provide observed relevance; unexposed retrieved stories remain unjudged. The historical catalogue can have missing abstracts or URLs and uses first observation rather than verified publication time for availability. Live event counts do not establish online CTR improvement. No model was retrained, no frontend was publicly deployed, and no Phase 10 work was started.

[Frontend setup and environment variables](../../frontend/README.md) and [backend API contracts](../../backend/README.md) provide the exact local startup and validation commands.
