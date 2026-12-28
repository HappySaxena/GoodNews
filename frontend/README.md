# GoodNews — Personalized Neural News Discovery

**Discover what matters to you.** This React, Vite and TypeScript interface serves the local historical GoodNews research catalogue through the frozen FastAPI recommendation backend. It does not provide live news, login, or model training.

## Run locally

Use the original GoodNews workspace with its local frozen artifacts for an immediate run. A GitHub clone contains source and aggregate reports but excludes restricted MIND data and trained artifacts; prepare those locally before starting the backend.

From the repository root, in terminal one:

```powershell
python -m pip install -e ".[backend]"
python -m uvicorn backend.app:app --host 127.0.0.1 --port 8000
```

In terminal two:

```powershell
cd frontend
npm ci
npm run dev
```

Visit `http://127.0.0.1:5173`. Use **127.0.0.1** for both services so the browser's SameSite=Lax anonymous session cookie is sent consistently. The frontend does not read the HttpOnly token. `GET /api/session` establishes or restores it before other requests. The backend enforces its rolling `SESSION_TTL_DAYS` inactivity limit; a missing or expired cookie starts a new anonymous session. An event rejected for an old session prompts a fresh session and feed. No historical MIND user identity is displayed.

| Environment variable | Default | Meaning |
| --- | --- | --- |
| `VITE_API_BASE_URL` | `http://127.0.0.1:8000` | Local FastAPI origin; see `.env.example` |

Backend settings (`GOODNEWS_ROOT`, `GOODNEWS_DB_PATH`, `SESSION_TTL_DAYS`, `GOODNEWS_COOKIE_SECURE`, `GOODNEWS_CORS_ORIGINS`) are described in [the backend guide](../backend/README.md). For local HTTP leave `GOODNEWS_COOKIE_SECURE=false`; set it true only when using local HTTPS. No public deployment is supported for the restricted research data.

The container build sets `VITE_API_BASE_URL` to an empty string so the browser uses its own origin and Nginx proxies API requests to the internal backend. The [synthetic demo configuration](../compose.demo.yaml) uses fictional articles and deterministic rules. Its banner, feed metadata, article details and Insights empty state identify that mode; no offline accuracy numbers are shown. The [deployment guide](../docs/deployment.md) lists both local Compose commands and all environment settings.

## Pages and interaction rules

- **For You:** 20-article frozen multi-source → LambdaMART → MMR feed, refresh action, category suggestions and actual frozen smoothed-CTR popularity list. New anonymous sessions can select up to five real catalogue categories. Explanations distinguish category-start, click-history and empty-history feeds.
- **Discover:** server-side title/category search and 12-article pagination, plus browseable categories.
- **Article:** provided title, abstract and metadata; original URL only when present, and five related items from frozen text similarity. No article body or missing image is fabricated; category artwork is a CSS fallback.
- **History:** confirmed clicks only, restored with the browser's backend cookie. Reset clears server-side clicks, interests, impressions and events; the next home visit offers onboarding again.
- **Insights:** actual saved offline retrieval, ranking, FAISS, MMR, ablation, validation/test and latency results, with scope labels and explicit limitations. Live event counts are separate. Architecture steps are interactive. Dark and light themes persist in local browser storage.

The feed response records **returned** IDs. `IntersectionObserver` sends an exposure event only after a card is at least 50% visible; clicking a feed card sends an impression-bound click event before navigation. Each article/type/impression is sent once in the browser, and the backend enforces idempotency and session ownership. Browsing search results or related articles has no eligible feed impression, so those links do not invent feedback. Live events never retrain the frozen models.

## Validation

```powershell
npm run lint
npm run test
npm run build
node scripts/verify-browser.mjs
```

The browser script uses installed local Chrome and the running backend/frontend services. It checks cold-start feed count, visible exposure attribution, click-driven personalization, cookie persistence, reset, search, category pagination, Insights interaction, dark mode and 390px mobile overflow. It saves screenshots and `browser_verification.json` under `reports/frontend/`. The screenshots remain local because some contain restricted historical article metadata. Run `python -m pytest -q` from the repository root for backend regressions.
