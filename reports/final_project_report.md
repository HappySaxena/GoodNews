# GoodNews Phase 10 — Production readiness and deployment preparation

> **2026-12-29 addendum:** The separate fictional synthetic demo is publicly deployed at [goodnews-synthetic-demo.onrender.com](https://goodnews-synthetic-demo.onrender.com). Its readiness endpoint and public API/browser workflows passed verification. Render's free ephemeral storage can reset live sessions. The trained MIND research edition remains local and private. Statements below describe the original preparation milestone.

**Date:** 2026-12-28
**Status:** Local application and synthetic demonstration verified; Docker startup awaiting a machine with a Docker engine. No public deployment, model retraining or post-test tuning occurred.

## Scope and frozen system

The research edition loads the Phase 7 frozen artifacts and verifies their hashes at startup. Its feed uses smoothed CTR (70%), weighted content (20%) and frozen two-tower FAISS FlatIP retrieval (10%) for 500 candidates, LambdaMART ranking and TF–IDF MMR at lambda 0.85 for 10 or 20 articles. Article metadata is historical MIND research data, not current news. Anonymous clicks and confirmed exposures stay in a separate local SQLite store; no historical MIND user ID is served. The Phase 7 model selection and final test metrics were not changed.

```mermaid
flowchart LR
    S[Anonymous session and click history] --> R[70/20/10 retrieval, K=500]
    R --> F[Train-fitted ranking features]
    F --> L[Frozen LambdaMART]
    L --> M[MMR 0.85]
    M --> A[10 or 20 article API feed]
    A --> V[Browser-visible exposure and valid click events]
    V --> S
```

## Integration and reliability work

- Added an explicit socket peer CIDR allowlist. The local default is loopback; the research and synthetic Compose files add only their fixed private proxy subnet. User supplied forwarding headers do not grant access.
- Added `/health/live` and `/health/ready` while retaining `/health` compatibility. Readiness still requires complete compatible frozen artifact loading in research mode.
- Added multi-stage frontend and CPU backend Dockerfiles. The backend uses the tested scientific package versions, a CPU PyTorch wheel, one Uvicorn worker, a non-root user and read-only container filesystem. The frontend uses an unprivileged Nginx image and same-origin API proxy.
- Added Compose files with separate named SQLite volumes. The research stack mounts models, processed data and reports read-only. The synthetic stack mounts none of those files.
- Added a 30 article, six category **fictional** catalogue and deterministic category rules for an artifact-free demonstration. Its API sets `historical_research_data=false`, model/index versions identify synthetic rules, the UI labels the mode, and Insights shows no model accuracy metrics. The synthetic rules are not a substitute for the trained research system.
- Preserved the existing rolling 30-day session enforcement, HttpOnly cookie, session bound idempotent events, click-driven history exclusion and reset behavior. A new test checks exact 30-day renewal and expiration.

## Verification

| Check | Actual result |
| --- | --- |
| Complete Python suite | **79 passed**, 2 pre-existing dependency warnings, 0 skipped; 75 tests in Phase 9, 4 added here |
| Frontend ESLint | Passed |
| Frontend Vitest | **4 passed** |
| Frontend production build | Passed; 2,107 modules transformed, output generated |
| Research edition real Chrome flow | Passed: cold start, onboarding, 20 article feed, visible exposure and click attribution, persisted cookie/history, clicked article exclusion, reset, search, pagination, Insights, dark theme, 390 px mobile |
| Synthetic edition real Chrome flow | Passed: fictional 20 article feed, no research metrics, click history and reset, 390 px mobile without horizontal overflow; 2 safe screenshots |
| Both Compose files | Parsed as YAML; static inspection of ports, mounts, health checks and networks completed |
| Docker container startup | **Not run**: Docker CLI and daemon absent on host and in Ubuntu WSL; WSL user has no passwordless system administration. Image build, container health and proxy behavior need verification on a Docker-capable machine. |

The research Chrome run produced **2 confirmed exposure events and 1 click event** in an isolated temporary database; cards returned by the feed were not counted as exposures before visibility. The screenshots from that flow remain local and Git ignored because they contain licensed article metadata. The two tracked README screenshots are from the synthetic flow only. The real browser check also verified mobile document width equaled the 390 px viewport.

## Direct HTTP performance

The [machine-readable benchmark](production/api_http_benchmark.json) starts one real Uvicorn server on loopback with a temporary SQLite database, waits for ready artifacts, then times complete `GET /api/feed?limit=20` HTTP requests with `time.perf_counter`. It does not add stage percentiles. Requests use the same frozen 70/20/10 retrieval, LambdaMART and MMR. Concurrent requests use distinct anonymous clients. Every request returned 20 articles and a distinct impression ID; there were **0 failures** across 171 measured or setup impressions. The timing excludes model startup but includes HTTP routing, session and SQLite work, retrieval, feature construction, ranking, MMR and response serialization.

| Workload | Requests | p50 ms | p95 ms | p99 ms |
| --- | ---: | ---: | ---: | ---: |
| Sequential cold session | 60 | 93.206 | 121.776 | 180.935 |
| 5 concurrent clients | 30 | 113.400 | 305.969 | 392.994 |
| 10 concurrent clients | 40 | 170.534 | 573.036 | 674.509 |
| Sequential one-click session | 40 | 91.699 | 132.531 | 239.697 |

Startup readiness took **12.182 s**. The test machine had an Intel Family 6 Model 154 processor, **8 physical / 12 logical cores** and **16.87 GB RAM**. Uvicorn process RSS was **757.2 MB after readiness** and **769.3 MB after the benchmark**. The single process holds a model lock around feed generation; p95 rose sharply with concurrent requests, so this configuration is suitable for local use and requires a measured capacity plan before any approved external demo. SQLite write contention and synchronized CPU inference are plausible contributors, but this experiment did not isolate their shares. Earlier Phase 7 direct in-process complete pipeline p50/p95/p99 was **75.847 / 126.410 / 188.919 ms** on a fixed 2,048 impression test sample; its request boundary differs from this real HTTP benchmark.

## Evaluation context and limitations

The final model configuration was selected from temporal validation before accessing original MIND dev labels. Full held-out **logged candidate** ranking covers all **73,152** test impressions: frozen LambdaMART NDCG@10 was **0.408699**, while saved pointwise LightGBM was **0.411463**. The frozen choice was retained. Full logged candidate MMR changed NDCG@10 to **0.408075** and ILD@10 from **0.988891 to 0.990861**. Full catalogue retrieval and generated feed ablations were measured on a predeclared **2,048 impression sample**, not the full test set: frozen multi-source all-positive Recall@500 was **0.033323**, below weighted content **0.058787**. The generated full feed recovered **12/24 observed clicks** at 10/20 articles; replacing the ranker with pointwise LightGBM recovered **26/51** on the same fixed sample. These are historical observed click matches, not relevance judgments for every newly retrieved article or live CTR improvement. See [Phase 7](final/phase_7_report.md) for metric definitions, eligibility coverage, ablations, failure cases and charts.

The catalogue is historical and the first-observation rule is only a conservative availability proxy. The frontend does not license or fetch full article bodies. A research-only local system does not yet have public service rights, production load validation, availability targets, backup restore verification or an online A/B result.

## Licensing and hosting investigation

The [official MIND page](https://msnews.github.io/) offers the dataset for **research purposes** under [Microsoft Research License Terms](https://github.com/msnews/MIND/blob/master/MSR%20License_Data.pdf). [Microsoft's Azure documentation](https://learn.microsoft.com/en-us/azure/open-datasets/dataset-microsoft-news) explains that full news article bodies are withheld because of licensing. This review did not establish redistribution or public serving rights for the research catalogue or model artifacts. The deployment decision is to keep the research stack local and private and use only the labelled synthetic mode for any future demonstration after separate operational approval. No public deployment occurred.

The observed ~0.77 GB backend RSS suggests investigating at least a **4 GB RAM / 2 vCPU** host for a small synthetic demo; this is a sizing hypothesis, not a tested recommendation. [AWS Lightsail](https://aws.amazon.com/lightsail/pricing/) lists a 4 GB / 2 vCPU / 80 GB Linux instance at **USD $24/month** and an 8 GB / 2 vCPU / 160 GB instance at **USD $44/month** on its published pricing page. Snapshots, overage, tax and operations can add cost. [Azure Container Apps billing](https://learn.microsoft.com/en-us/azure/container-apps/billing) varies with usage and associated resources, so no fixed total was assigned. No cloud resource was provisioned.

## Next operational gates

1. On a Docker-capable machine, build both images, run each Compose file, check the proxy, ready probe, cookie persistence and volume restore, and rerun the browser and load checks inside the containers.
2. Obtain explicit rights review before making any MIND-derived content, features or artifacts publicly available. Keep synthetic and research volumes separate.
3. Measure sustained traffic and concurrency on the intended host, add request limits, HTTPS, secure cookies, backups, monitoring and alerts before any approved external demo.
4. If a real news product is pursued, secure current article feeds and licenses, revisit model selection on a new validation design, and use a randomized online A/B test before claiming user benefit.

Phase 10 stops at deployment preparation. No backend/frontend model retraining, final-test tuning or public deployment was performed.
