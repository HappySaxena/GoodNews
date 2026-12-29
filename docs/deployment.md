# Deployment preparation

## Live deployments

GoodNews currently has two distinct live deployments:

1. **Real MIND historical research deployment (Modal + Neon PostgreSQL):** [`https://happysaxena--goodnews-historical-research-web.us-east.modal.run`](https://happysaxena--goodnews-historical-research-web.us-east.modal.run)
   - Serves the full frozen Phase 7 pipeline (70/20/10 multi-source retrieval → 500 candidates → LambdaMART → MMR λ=0.85) over the **51,282-article** MIND-small test-eligible catalogue (`model_version: 545bc50a49199bee`, `index_version: 407b4a1c69e78a5d`, `historical_research_data: true`).
   - Private inference bundle (`213,753,886` bytes, 35 files + `bundle_manifest.json`) is mounted read-only at `/app/private/bundle` from Modal volume `goodnews-research-inference`.
   - Durable anonymous sessions, clicks, impressions, and events persist in Neon PostgreSQL via the `goodnews-neon` Modal secret (`DATABASE_URL`).
   - Same-origin FastAPI + React/TypeScript build (`modal_research.py`: 1 CPU, 2048 MiB RAM, `min_containers=0`, `max_containers=1`, `scaledown_window=30`, `GOODNEWS_RATE_LIMIT_PER_MINUTE=120`, `GOODNEWS_COOKIE_SECURE=true`).
2. **Synthetic demo (Render):** [`https://goodnews-synthetic-demo.onrender.com`](https://goodnews-synthetic-demo.onrender.com)
   - Serves 30 fictional articles with deterministic category rules (`GOODNEWS_SYNTHETIC_DEMO=true`, `model_version: synthetic-rules-v1`) and ephemeral local SQLite storage. Remains separate and unaffected.

## Modal research deployment, diagnostics, and operations

### Root cause and resolution of the initial HTTP 503

The initial deployment of `goodnews-historical-research` (`ap-WHd4VrNIT2PJR5ZFrKXBYS`, v1) returned HTTP `503` on `/health`. Modal application logs showed:

- `src/pulserank/multisource.py` imported `load_trained_retriever` at module top level from `pulserank.train_two_tower`, which imported `matplotlib` at module top level. Because `matplotlib` is a `dev` dependency excluded from the serving image in `modal_research.py`, `_load_frozen()` raised `ModuleNotFoundError: No module named 'matplotlib'`, leaving `app.state.ready = False`.
- Inspection also revealed that `frontend/dist` had been built locally without `VITE_API_BASE_URL`, baking `http://127.0.0.1:8000` into the JS bundle instead of using same-origin `/api/...` calls. (In Windows PowerShell, `$env:VITE_API_BASE_URL=""` unsets the environment variable; setting `$env:VITE_API_BASE_URL="/"` causes `frontend/src/api.ts` to strip the trailing slash and produce `""`.)

**Fixes applied:**
- Moved `from pulserank.train_two_tower import load_trained_retriever` inside `load_selected()` in `src/pulserank/multisource.py` and added a regression test in `tests/test_multisource.py`.
- Rebuilt `frontend/dist` with `VITE_API_BASE_URL="/"` so the SPA uses same-origin requests.

### Redeployment, monitoring, rollback, and cost control

```powershell
# 1. Build same-origin frontend bundle (PowerShell: "/" strips to "" in api.ts)
Push-Location frontend
$env:VITE_API_BASE_URL = "/"
npm.cmd run lint
npm.cmd run test
npm.cmd run build
Pop-Location

# 2. Verify Python suite before deploying
python -m pytest -q

# 3. Redeploy to Modal (reuses existing app, volume, secret, and cached base image layers)
$modal = "$env:APPDATA\Python\Python311\Scripts\modal.exe"
& $modal deploy modal_research.py
```

- **Monitoring:** `& $modal app info goodnews-historical-research`, `& $modal app stats goodnews-historical-research`, `& $modal app logs goodnews-historical-research --tail 100`.
- **Rollback:** `& $modal app history goodnews-historical-research` to list deployment versions, then `& $modal app rollback goodnews-historical-research <version>` (or `modal app stop goodnews-historical-research` to take the endpoint offline immediately).
- **Cost control:** Keep `min_containers=0`, `max_containers=1`, and `scaledown_window=30` in `modal_research.py`; do not poll `/health` on a schedule (which prevents scale-to-zero). Check spend with `& $modal billing summary` and `& $modal billing report --for "this month"`. Do not re-upload `goodnews-research-inference` unless bundle integrity changes.

## Neon project link

The repository is linked locally to Neon project `jolly-truth-66243336` in organization `org-nameless-moon-34343199` using the official `neon init` command for Codex. `neon.ts`, root package manifests and project Codex skills are versioned. The generated `.env.local` and `.neon` files are ignored; they contain local credentials and branch selection. Codex MCP configuration was installed in the user profile. Restart Codex to load it.

**Linking note:** The Render synthetic demo continues to use local SQLite (`GOODNEWS_SYNTHETIC_DEMO=true`), while the Modal real-MIND deployment uses the `goodnews-neon` Modal secret (`DATABASE_URL`) connected to Neon PostgreSQL. Do not commit `.env.local` or add `DATABASE_URL` to frontend build variables.

## Public synthetic demo (verified 2026-12-29)

The live site is [goodnews-synthetic-demo.onrender.com](https://goodnews-synthetic-demo.onrender.com). Its public [readiness endpoint](https://goodnews-synthetic-demo.onrender.com/health/ready) returned HTTP 200 with 30 fictional articles and synthetic model/index version labels. A fresh public API run passed page loading, initial 20-article feed, onboarding, click feedback, changed recommendations, session isolation, analytics and reset. A headless Chrome run passed click and history across refresh, changed feed, Insights and 390px mobile layout without horizontal overflow or browser errors. These checks were performed on 2026-12-29; they do not prove long-term uptime or 30-day data retention. The free web service costs $0 within Render's free limits, spins down after 15 minutes without requests, and can take about a minute to restart. Its SQLite file is ephemeral, so preferences and history can reset after spin down, restart or redeploy.

The public demo uses deterministic category rules over fictional articles and anonymous click history. It does **not** load MIND data, trained model artifacts, FAISS, LambdaMART or research evaluation metrics. The full research stack remains local.

## Earlier deployment audit (2026-12-29)

At the start of this audit there was no public frontend or backend URL and no GitHub Actions deployment workflow. The later Render deployment is recorded above. The GitHub push succeeded through Git credentials even though `gh auth status` reported an invalid CLI token.

`backend/Dockerfile.public-demo` is a small, single-origin build of the existing React frontend and FastAPI synthetic backend. It installs only FastAPI and Uvicorn, and includes no MIND data, trained artifacts, research analytics or historical IDs. For a host with a persistent volume, mount it at `/var/lib/goodnews`, set `GOODNEWS_DB_PATH=/var/lib/goodnews/demo.sqlite`, `GOODNEWS_COOKIE_SECURE=true`, and use an HTTPS public URL. The health check is `/health/ready`; one process serves both the UI and API, so browser cookies remain same origin. The port uses the host's `PORT` variable. Render built and started this image for the verified public demo.

`render.yaml` configures a single free Render web service using this image and `/health/ready`. The user authorized deployment with the session reset limitation. Render's free web services spin down after inactivity and discard local filesystem changes on restart or spin down. A SQLite database on that tier therefore **cannot guarantee** 30 day inactivity session retention: visitors may lose preferences and clicks after any spin down, restart or redeploy. The browser cookie's 30 day expiry does not restore missing database state. Render persistent disks require a paid service. Do not attach paid resources without explicit approval. Neon offers a potentially suitable free Postgres tier with durable storage and scale to zero, but it is not connected or integrated with this SQLite store. Render free Postgres expires after 30 days; Supabase free projects may pause after inactivity. The public demo was validated after deployment before its live link was published.

GoodNews has two local Compose configurations. `compose.yaml` serves the **licensed historical research catalogue** from local bind mounts. `compose.demo.yaml` serves only **fictional articles with deterministic category rules** and mounts no research data or model artifacts. Neither configuration was publicly deployed in Phase 10. Both bind the frontend to loopback and keep the backend on a private Compose network.

## Prerequisites and commands

Install a Docker engine with Compose. On Windows, [Docker Desktop's WSL 2 prerequisites](https://docs.docker.com/desktop/features/wsl/) apply. The research edition requires the locally generated paths below; the private Git repository does not include them:

| Host path | Container path | Purpose |
| --- | --- | --- |
| `artifacts/` | `/app/artifacts` (read-only) | Frozen trained models, fitted transformations, FlatIP index |
| `data/processed/` | `/app/data/processed` (read-only) | Local catalogue, temporal metadata, feature schema |
| `reports/` | `/app/reports` (read-only) | Frozen manifest and aggregate analytics |
| Compose `sessions` volume | `/var/lib/goodnews` | Anonymous live SQLite sessions and events |

The research startup checks `reports/final/frozen_configuration.json` against saved model hashes, the 51,282 article FlatIP index and the selected 70/20/10 → 500 → LambdaMART → MMR 0.85 configuration. `/health/ready` returns 503 on missing or incompatible artifacts. The image starts one Uvicorn worker, loads models once, uses CPU PyTorch wheels and keeps the root filesystem read-only. The backend is not exposed as a host port.

```bash
docker compose -f compose.yaml up --build -d
docker compose -f compose.yaml ps
curl http://127.0.0.1:8080/health/ready
# UI: http://127.0.0.1:8080 ; OpenAPI: http://127.0.0.1:8080/docs
docker compose -f compose.yaml down
```

```bash
docker compose -f compose.demo.yaml up --build -d
curl http://127.0.0.1:8081/health/ready
# Fictional demo: http://127.0.0.1:8081
docker compose -f compose.demo.yaml down
```

Do not use `down -v` if the live session history must be retained. The demo has a separate `demo_sessions` volume. Use the SQLite backup API for consistent copies of a running database; test a restore before relying on a backup. Keep bind-mounted research files and database backups out of public image registries.

## Configuration

Copy `.env.example` only when changing Compose defaults. It contains no secrets. `VITE_API_BASE_URL` is an empty string in the container build so the browser uses the same-origin Nginx proxy. For local Vite development, omit it to use `http://127.0.0.1:8000`. A nonempty URL can be set at build time for a different approved setup.

| Variable | Default | Scope |
| --- | --- | --- |
| `GOODNEWS_FRONTEND_PORT` | `8080` | Research frontend host loopback port |
| `GOODNEWS_DEMO_PORT` | `8081` | Synthetic frontend host loopback port |
| `GOODNEWS_ROOT` | Repository path locally, `/app` in image | Artifact and report root |
| `GOODNEWS_DB_PATH` | `data/processed/live/goodnews.sqlite` locally | SQLite path; Compose uses persistent volume |
| `SESSION_TTL_DAYS` | `30` | Rolling inactivity expiry, enforced by backend |
| `GOODNEWS_COOKIE_SECURE` | `false` for loopback HTTP | Set `true` behind an approved HTTPS reverse proxy |
| `GOODNEWS_CORS_ORIGINS` | Local Vite origins | Empty in Compose because requests are same origin |
| `GOODNEWS_ALLOWED_CLIENT_CIDRS` | Loopback networks | Explicit Docker internal subnet added by Compose |
| `GOODNEWS_SYNTHETIC_DEMO` | `false` | Fictional catalogue and deterministic rules; no frozen model loading |
| `VITE_API_BASE_URL` | Local backend URL in Vite dev | Empty string in Docker for same-origin proxy |

The proxy CIDR is checked against the socket peer address, not user-supplied forwarded headers. Compose fixes its internal subnet so only its own Nginx proxy and loopback health probe are allowed. Keep both published ports bound to `127.0.0.1`; do not expose the research backend on an external interface. A future public synthetic deployment needs HTTPS, secure cookies, request limits, operational authentication, backups and a fresh capacity test.

## Licensing review and deployment decision

The [official MIND download page](https://msnews.github.io/) says the dataset is available for **research purposes under [Microsoft Research License Terms](https://github.com/msnews/MIND/blob/master/MSR%20License_Data.pdf)**. [Microsoft's Azure dataset documentation](https://learn.microsoft.com/en-us/azure/open-datasets/dataset-microsoft-news) says full news article bodies are not downloadable because of licensing. This review does not establish rights to redistribute article metadata, trained artifacts derived from it, or to publicly serve it. The research edition therefore remains local and private. For any public demonstration, use the separate synthetic configuration, which has fictional text, no original links, no MIND mounts, no model artifacts and no offline accuracy claims. Obtain rights review before changing that decision.

## Hosting requirements and cost investigation

The measured local backend RSS was **757 MB after startup and 769 MB after a real HTTP benchmark**, excluding container runtime and reverse proxy overhead. A 2 GB machine may be tight while building images or loading model files; **4 GB RAM / 2 vCPU** is an investigation starting point, not a tested capacity recommendation. [AWS Lightsail's official pricing page](https://aws.amazon.com/lightsail/pricing/) lists an illustrative Linux plan at **USD $24/month** for 4 GB, 2 vCPU and 80 GB storage, and **USD $44/month** for 8 GB, 2 vCPU and 160 GB. The displayed plan price excludes possible storage snapshots, transfer overages, domain, taxes and operations. [Azure Container Apps billing](https://learn.microsoft.com/en-us/azure/container-apps/billing) depends on running vCPU/GiB seconds, requests and related resources; a fixed price cannot be inferred from the current local benchmark. Review current regional prices and run a container load test before budgeting. No cloud resources were provisioned.

## Verification status

The full Python suite, frontend lint/tests/build, real HTTP benchmark and Chrome flows run locally. Both Compose files parse as YAML and have separate named session volumes, read-only research mounts and loopback host bindings. Docker startup itself was **not verified on this workstation**: no Docker CLI or engine was installed, and the existing Ubuntu WSL instance had no Docker daemon or passwordless system administration. Run the commands above on a Docker-capable machine before considering the container configuration validated. The [final project report](../reports/final_project_report.md) records exact test counts and benchmark data.
