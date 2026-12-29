# GoodNews

> **[Try Live Historical Research App (Modal)](https://happysaxena--goodnews-historical-research-web.us-east.modal.run)** · Full frozen MIND-small models (Two-Tower + FAISS FlatIP + TF-IDF + Smoothed CTR → LambdaMART → MMR λ=0.85, 51,282 articles) with Neon PostgreSQL anonymous sessions. Cold start after inactivity takes ~10–15 s while loading the private inference bundle.
>
> **[Try Live Synthetic Demo (Render)](https://goodnews-synthetic-demo.onrender.com)** · Fictional articles with deterministic category-based rules (30 fictional articles, SQLite, no MIND data or trained models). Free hosting may take about a minute to wake and may reset preferences and clicks after inactivity, restart, or redeploy.

**Personalized Neural News Discovery** · *Discover what matters to you.*

GoodNews is a personalized historical news recommendation system trained on Microsoft MIND-small. It combines popularity, TF–IDF content matching and a two-tower neural retriever; LambdaMART orders 500 candidates and MMR selects a diverse feed of 10 or 20. A FastAPI service and React site provide anonymous sessions, search, reading history and an offline evaluation dashboard. The catalogue contains historical MIND research metadata, **not live news**. No online CTR lift is claimed.

![GoodNews synthetic desktop demonstration](docs/images/synthetic-demo-desktop.png)

<details><summary>Mobile demonstration</summary>

![GoodNews synthetic mobile demonstration](docs/images/synthetic-demo-mobile.png)

</details>

The Render public demo and screenshots above use **fictional synthetic articles and deterministic rules** (30 articles, SQLite). The Modal research deployment and local research edition serve the **frozen trained models and 51,282-article MIND-small test-eligible catalogue** from a private Modal volume (`goodnews-research-inference`) with durable anonymous sessions in Neon PostgreSQL (`goodnews-neon` secret). No MIND article text, raw logs, model weights, or historical user identities are committed to Git.

## System at a glance

```mermaid
flowchart LR
    A[Anonymous cookie session<br/>click history or chosen categories] --> R
    R[Retrieval] --> P[Smoothed CTR<br/>70% quota]
    R --> C[Weighted TF-IDF content<br/>20% quota]
    R --> N[Two-tower user embedding<br/>FAISS FlatIP · 10% quota]
    P --> M[Merge and deduplicate<br/>500 eligible candidates]
    C --> M
    N --> M
    M --> F[Leakage-safe frozen features]
    F --> L[LambdaMART relevance score]
    L --> D[MMR λ = 0.85<br/>TF-IDF article similarity]
    D --> O[10 or 20 article feed]
    O --> E[Visible exposures and valid clicks<br/>anonymous SQLite session]
    E --> A
```

The saved model and index hashes are checked at backend startup. Only actual visible exposures and valid clicks become live events; returned or unseen articles are never invented as feedback. The [architecture and final evaluation report](reports/final/phase_7_report.md) and [Phase 10 project report](reports/final_project_report.md) explain the exact frozen configuration.

## Evaluation design and measured results

MIND-small train impressions were sorted by timestamp into **125,572 temporal-training** and **31,393 validation** groups. The original MIND dev split was held out until the Phase 7 configuration was frozen, then used once for final evaluation. Ranking features and fitted text, category, SVD and neural parameters use temporal-training knowledge only. The final logged-candidate test evaluation covers **73,152 original impressions**; retrieval and generated-feed ablations use a **predeclared 2,048-impression sample**. These settings answer different questions and must not be read as one combined accuracy measure.

| Model | Validation logged NDCG@10 | Held-out logged NDCG@10 |
| --- | ---: | ---: |
| Smoothed CTR | 0.305381 | 0.304145 |
| Weighted content | 0.365705 | 0.392720 |
| Logistic regression | 0.331407 | 0.323251 |
| Pointwise LightGBM | 0.391491 | **0.411463** |
| **Frozen LambdaMART** | **0.392117** | 0.408699 |

LambdaMART was selected on validation NDCG@10 before test results. Pointwise LightGBM later scored higher on the held-out logged candidates; the frozen choice was not changed. The selected MMR policy raised logged-test intra-list diversity@10 from **0.988891 to 0.990861**, while NDCG@10 changed from **0.408699 to 0.408075**. On the fixed retrieval sample, all-positive Recall@500 was **0.033323** for the frozen multi-source system versus **0.058787** for weighted content alone; the 500 candidate list covers **56.10%** of the eligible catalogue across sampled impressions. [Full model tables](reports/final/phase_7_report.md) include MRR, AUC, probability metrics for pointwise models, coverage and eligibility denominators.

| Fixed 2,048-impression generated-feed configuration | Observed-click Recall@10 | Recall@20 |
| --- | ---: | ---: |
| Frozen full system | 0.003772 | 0.007545 |
| Popularity-only retrieval | 0 | 0 |
| No content retrieval | 0.004401 | 0.006287 |
| No neural retrieval | 0.004087 | 0.007545 |
| Pointwise LightGBM in place of LambdaMART | **0.008174** | **0.016033** |
| Relevance-only, without MMR | 0.004715 | 0.009117 |

These are observed historical clicks, not complete relevance judgments for newly retrieved articles. The frozen system found 12 and 24 observed clicks at feed sizes 10 and 20. The ablations are diagnostic; no model was retuned on the test set.

### Measured performance

On an 8 physical core, 16.87 GB Windows machine, direct warm **real HTTP** requests for the complete 20 article API feed measured **93.2 / 121.8 / 180.9 ms p50/p95/p99** across 60 sequential cold-session requests. With 10 concurrent clients, the corresponding figures were **170.5 / 573.0 / 674.5 ms** across 40 requests; all completed. The backend process held about **757 MB RSS** after loading and **769 MB** after this benchmark. The single worker and model lock serialize model work under load. These local measurements do not establish production-scale capacity. [Benchmark JSON](reports/production/api_http_benchmark.json) and [methodology](reports/final_project_report.md) include counts and hardware. Earlier direct in-process frozen-pipeline p50/p95/p99 was **75.8 / 126.4 / 188.9 ms** on the fixed test sample; it excludes HTTP and server overhead.

## Run locally

Use Python 3.11 and Node 22. Restore your own licensed MIND archives under `data/raw/`, then follow the phase commands below to reproduce the frozen `artifacts/`, `data/processed/` and local aggregate reports. These files are intentionally absent from Git. With the artifacts already present:

```powershell
python -m pip install -e ".[backend,dev]"
$env:PYTHONPATH=(Resolve-Path src).Path
python -m uvicorn backend.app:app --host 127.0.0.1 --port 8000
```

In another terminal:

```powershell
cd frontend
npm.cmd ci
npm.cmd run dev
```

Open `http://127.0.0.1:5173`. The local API documentation is at `http://127.0.0.1:8000/docs`; `/health/live` checks the process and `/health/ready` checks the frozen artifacts. The [API contract](backend/README.md) lists all session, feed, article, event, history, reset and analytics routes. Use `npm` in shells that permit the PowerShell shim; `npm.cmd` works with the default restricted PowerShell policy.

### Docker Compose preparation

The research stack uses `compose.yaml`. It mounts local `artifacts/`, `data/processed/` and `reports/` read-only, stores anonymous sessions in a named volume, and binds the frontend to `127.0.0.1:8080` only. The backend is internal to the Compose network. The same-origin Nginx proxy forwards `/api`, `/health`, `/docs` and `/openapi.json`.

```bash
docker compose up --build -d
docker compose ps
curl http://127.0.0.1:8080/health/ready
docker compose down
```

Open `http://127.0.0.1:8080` and `http://127.0.0.1:8080/docs`. To run a demonstration **without any MIND data or model artifacts**, use `docker compose -f compose.demo.yaml up --build -d` and open `http://127.0.0.1:8081`. Its fictional catalogue and rule-based feed are labelled throughout the app; its Insights page shows no model metrics. Docker startup still needs verification on a machine with a Docker engine; this Windows environment had neither Docker CLI nor an available engine. See [deployment preparation](docs/deployment.md) for paths, variables, checks and licensing limits.

## API and privacy

The backend exposes `POST /api/sessions`, `GET /api/feed`, `GET /api/articles`, `GET /api/articles/{article_id}`, `POST /api/events`, `GET /api/history`, `POST /api/preferences/reset`, `GET /api/analytics` and health routes. Anonymous session IDs are cryptographically random and stored in HttpOnly cookies with rolling 30-day backend expiration. SQLite (local/Render demo) or Neon PostgreSQL (Modal research deployment) records returned impression IDs across feed, popular, discovery, and related-article lists separately from confirmed exposures and clicks; events are idempotent and session-bound. No historical MIND user IDs are served. `GOODNEWS_COOKIE_SECURE=true` is required if an approved deployment later uses HTTPS.

## Licensing, limits and next work

[Microsoft's MIND page](https://msnews.github.io/) says downloads are for research under [Microsoft Research License Terms](https://github.com/msnews/MIND/blob/master/MSR%20License_Data.pdf). [Microsoft's dataset documentation](https://learn.microsoft.com/en-us/azure/open-datasets/dataset-microsoft-news) also says full article bodies are withheld because of licensing. Appropriate permission for the intended MIND research deployment on Modal was obtained by the owner; private model/data artifacts remain on the private `goodnews-research-inference` Modal volume (never in Git or public endpoints), while the separate Render synthetic demo serves fictional content and category rules.

Known limits include historical rather than current news, expired original dataset URLs (`assets.msn.com/labs/mind/*.html` across all 51,282 articles now redirect to an inaccessible Azure Storage page with `PublicAccessNotPermitted`, as noted in [Microsoft's MIND documentation](https://github.com/msnews/msnews.github.io/blob/master/assets/doc/introduction.md)), first-observation eligibility as a proxy for publication time, incomplete judgments for newly retrieved items, a weak held-out multi-source allocation relative to content alone, and rising latency under concurrency. To handle expired dataset URLs without fabricating publisher links or bulk-scraping, [ArticlePage.tsx](frontend/src/pages/ArticlePage.tsx) preserves original dataset metadata and article IDs, explains that the historical dataset source URL has expired, and replaces expired `assets.msn.com/labs/mind/` links with a **Find original article** button that opens a URL-encoded Google search for the exact article title in a new tab (while preserving **Open original** for any non-expired direct publisher links and **Link unavailable** for synthetic articles without URLs). Future work should secure explicit dataset and article rights before any public service, test capacity in containers, add authenticated operations and backups, and run a properly randomized online experiment before making user-outcome claims.

## Research implementation history

## Setup and ingestion

Use Python 3.11. Create and activate a virtual environment, then run:

```bash
python -m pip install -e ".[dev]"
python -m pytest
python -m pulserank.ingest
```

The last command downloads the [official train archive](https://mind201910small.blob.core.windows.net/release/MINDsmall_train.zip) and [official dev archive](https://mind201910small.blob.core.windows.net/release/MINDsmall_dev.zip). For offline use, place both archives in `data/raw/` with their official names, or pass `--train-archive PATH --dev-archive PATH`. Existing extracted `data/raw/train/{news,behaviors}.tsv` and `data/raw/dev/{news,behaviors}.tsv` are also accepted. Extraction retains original TSV and embedding files. Archives stay intact. If a download is interrupted, rerun the command; temporary `.part` files are removed.

In a network restricted environment with dependencies already installed, supply the archives manually. On PowerShell, `$env:PYTHONPATH='src'; python -m pulserank.ingest` runs directly without installation. A normal editable install needs `setuptools` and `wheel` available to pip.

MIND is supplied for research under [Microsoft Research License Terms](https://learn.microsoft.com/en-us/azure/open-datasets/dataset-microsoft-news). Review those terms before downloading or redistributing. Raw data, processed tables, model artifacts and secrets are Git ignored. Keep user IDs out of future UI and logs.

## Layout and schemas

`data/raw/{train,dev}/` contains the source TSV files. `data/processed/{train,dev}/` contains three Parquet files per split. `data/processed/ingestion_summary.json` contains measured split totals. All IDs are strings and optional news metadata is an empty string when absent.

| File | Columns |
| --- | --- |
| `news.parquet` | `split`, `news_id`, `category`, `subcategory`, `title`, `abstract`, `url`, `title_entities`, `abstract_entities` (entity fields retain source JSON text) |
| `impressions.parquet` | `split`, `impression_key`, `impression_id`, `user_id`, `timestamp` (naive source time), `history` (ordered string list), `candidate_ids` (ordered string list), `labels` (aligned binary list) |
| `candidates.parquet` | `split`, `impression_key`, `position` (zero based), `news_id`, `label` (binary) |

`impression_key` is `<split>:<source impression ID>` because source IDs may overlap between train and dev. Candidates are only those actually shown in an impression. Unseen articles are never created as negatives. History is preserved exactly as supplied for that impression; no later history is joined in. Missing article metadata is counted but does not remove a candidate or history item.

The ingester rejects malformed TSV width, invalid timestamps, candidate labels other than `0` or `1`, duplicate candidate IDs within an impression, duplicate impression IDs within a split, invalid entity JSON and conflicting news metadata. Identical repeated news rows are deduplicated and counted. Validation errors identify source file and line; a failed run should be corrected before using its output. Each split is handled independently.

## Current status

See [PROGRESS.md](PROGRESS.md). Run `python -m pytest` and `python -m pulserank.ingest` to reproduce validation and actual counts.

## Phase 1B EDA

Install the `dev` extras and run `python -m pulserank.eda`, then open `notebooks/01_eda.ipynb`. For a machine where Jupyter kernel sockets are blocked, run `python scripts/execute_notebook.py` to execute every notebook code cell in one process. It writes charts, per-article and category CSV files, daily interaction tables and `reports/eda/summary.json`. Matplotlib renders all charts; seaborn styling is used when installed. The EDA reads candidate Parquet in bounded batches and keeps candidate groups through impression keys.

Detailed user behavior, labels, article CTR and temporal category analysis use **train only**. Dev reads only impression structure, timestamps and identifiers for overlap checks. Dev click outcomes are never loaded by EDA. A zero label is a nonclick on an exposed candidate; unexposed articles are not negatives. Impression times are interaction times, not article publication times. EDA does not fit transformations, train models or create a new split.

The recorded run found 50,000 train users, 51,282 metadata articles, 156,965 impressions, 5,843,444 exposures and 236,344 clicks (4.0446% CTR). It found 2,666 missing abstracts and no other empty metadata fields. The median impression has 24 candidates and one click; the median history has 19 items. Train timestamps span 2019-11-09 through 2019-11-14, and dev begins 2019-11-15. See `reports/eda/findings.md` for interpretation and `summary.json` for full statistics.

## Phase 1C temporal split

Run `python -m pulserank.temporal` after ingestion. This sorts original MIND train **impressions** by timestamp and impression key, puts approximately the earliest 80% in temporal train and the rest in validation, and keeps equal timestamps on one side. Original MIND dev remains the reserved test set. The run writes `data/processed/temporal/{train,validation,test}/{impressions,candidates}.parquet`, `article_eligibility.parquet` and `split_metadata.json`. Run `python scripts/validate_temporal.py` to verify source coverage, chronology, candidate order and grouping. With no editable install, set `PYTHONPATH=src` first (PowerShell: `$env:PYTHONPATH=(Resolve-Path src).Path`).

The actual split has 125,572 train impressions (4,579,191 candidates), 31,393 validation impressions (1,264,253 candidates) and 73,152 test impressions (2,740,998 candidates). Train ends at `2019-11-13T20:36:19`, validation starts at `2019-11-13T20:36:26`, and test starts at `2019-11-15T00:00:01`; no chronology violation was found. Original split-qualified keys (`train:<id>`, `dev:<id>`) remain intact, and every original per-impression history is preserved. Empty histories and unseen users are retained.

For validation, an article is eligible only if its ID appeared in a training impression's history or candidates **strictly before** the first validation timestamp. For test, the pool also uses validation histories and candidate exposures, but no validation labels. This is an observation-based proxy, not a publication timestamp or proof of article availability. Articles first observed later have unknown earlier availability and are conservatively excluded. The validation pool covers 30,539 of 48,488 held-out positive candidates (62.98%). The test pool covers 2,192,071 of 2,740,998 candidate references (79.97%); test positive coverage is deliberately unreported to preserve the reserved test outcomes.

Future popularity and CTR features for a training impression must use only training observations at **strictly earlier timestamps**. Validation and test ranking inputs may use label-derived counts from the temporal training partition only. The `training_feedback_before` helper enforces the time and training boundary on such counts. Any future fitted text or numeric transformation must fit on temporal train only and then be applied unchanged. No features, transformations or recommendation models were fitted here.

## Phase 2A popularity retrieval baseline

Run `python -m pulserank.baseline` to fit three frozen temporal-train scoring models (click count, exposure count and Bayesian-smoothed CTR), tune CTR alpha on validation, compare retrieval metrics at K = 10, 50, 100, 200 and 500, and save `artifacts/popularity/{counts.parquet,metadata.json}` plus `reports/baselines/` metrics, charts and selection. Run `python scripts/execute_popularity_notebook.py` to execute the reproducible `notebooks/02_popularity_baseline.ipynb` without a Jupyter kernel socket. In this restricted environment set `$env:PYTHONPATH=(Resolve-Path src).Path` in PowerShell before module commands. Example inference: `python -m pulserank.popularity --strategy smoothed_ctr --k 10 --history N1 N2`. It returns article IDs, titles and scores. Score ties break by article ID. Articles without train interactions get zero click/exposure count or the global CTR prior. The same history exclusion policy applies to all three strategies and is intended for later retrieval models.

Retrieval evaluates against the conservative prevalidation article pool, excluding each impression's previously clicked history. Eligible-positive recall divides by clicked candidates in that pool and outside history; impressions without eligible positives are omitted from eligible macro recall. All-positive recall divides by every clicked candidate and counts unavailable or history-excluded clicks as misses. Micro metrics pool counts; macro metrics average per impression. Catalogue coverage divides distinct recommended IDs by the eligible catalogue size. Latency is warm top-500 ID retrieval only. These are **full-catalogue retrieval metrics**, separate from ranking within logged impressions. No test labels or test metrics are used. See [baseline findings](reports/baselines/findings.md) for actual results and limitations.

## Phase 2B content retrieval

Run `python -m pulserank.content_baseline` to fit TF-IDF on title plus available abstract and one-hot category/subcategory encodings, tune text/category weights on validation, and compare content retrieval with all three popularity baselines. Fitting uses only metadata for the fixed 47,367 prevalidation train-known articles. Sparse matrices, vectorizer, encoder and article index are saved in `artifacts/content/`; evaluation tables, charts, analysis and selection are saved in `reports/content/`. Run `python scripts/execute_content_notebook.py` to execute `notebooks/03_content_based.ipynb` without kernel sockets. With no editable install, set `$env:PYTHONPATH=(Resolve-Path src).Path` in PowerShell first.

`python -m pulserank.content --strategy weighted --k 10 --history N1 N2` returns eligible article IDs, titles, combined scores, text cosine similarities and category affinities. Strategies are `text`, `category` and `weighted`; `--weight` sets the text share, with the validation-selected weight used by default. K supports 10, 50, 100, 200 and 500. Each impression uses only its original historical clicks for mean-pooled text and category profiles. Unknown history IDs are skipped; empty or unusable profiles use the selected Phase 2A smoothed-CTR fallback. All content strategies exclude previously clicked IDs, use deterministic score then article-ID ordering, and use the same fixed eligible catalogue and Phase 2A metric denominators.

The selected blend is 0.75 text / 0.25 category. Validation eligible micro Recall@100 is **3.196%**, all-positive micro Recall@100 **1.998%**, and catalogue coverage at K=100 **90.534%**. The selected smoothed-CTR baseline reaches **5.419%**, **3.388%** and **0.215%**, respectively. See [content findings](reports/content/findings.md) for history-length, fallback, missing-abstract and failure analysis. Content similarity is computed in sparse batches; the complete impression-by-catalogue matrix is never materialized. The original MIND dev test remains untouched.

## Phase 3A two-tower preparation

Phase 2B's baseline comparison and failure analysis also satisfy the planned Phase 2C comparison work; those results remain in `reports/content/`. Phase 3A adds architecture and data preparation only. Run `python -m pulserank.neural_data` to fit **128-D TruncatedSVD** on the existing train-fitted sparse TF-IDF matrix, concatenate **278** category/subcategory dimensions, and prepare one contrastive example per usable temporal-training positive. It samples up to **four** exposed nonclicked, nonhistory negatives per positive with seed 42 and keeps the last **50** original history IDs. Compact features and memory-mappable example arrays are saved under `artifacts/two_tower/`. The command checks that fitted article IDs match the fixed train-known eligibility pool and rejects a nontraining impression path.

`src/pulserank/two_tower.py` defines a shared item MLP (`406 → 256 → 64`) for candidates and historical articles, masked mean pooling, a separate user MLP (`64 → 128 → 64`), L2-normalized outputs, dot-product scores, and temperature-scaled contrastive softmax loss. Padded history entries and negatives are masked. Empty or entirely unknown histories use the selected Phase 2A popularity model at inference. The default architecture has **137,216 trainable parameters**. Scores are similarities, not calibrated click probabilities. `TwoTowerDataset` and `make_dataloader` support CPU or CUDA through standard PyTorch device moves, with zero DataLoader workers by default for Windows.

Run `python scripts/validate_two_tower.py` for one real-batch shape/gradient check and a separate synthetic-only overfit smoke test, then `python -m pytest -q`. See [the architecture diagram and data report](reports/neural/architecture.md) and `reports/neural/architecture_validation.json` for equations, measured example counts, and resource estimates. This environment used CPU; CUDA performance and VRAM consumption were not measured. No full MIND training or final-test evaluation was performed.

## Phase 3B two-tower training

`src/pulserank/train_two_tower.py` trains on **temporal train only**, resampling exposed nonclick negatives deterministically with `seed + epoch`. It supports configurable batch size, negatives, temperature, 64-D embedding/hidden dimensions, AdamW, gradient clipping, optional CUDA AMP, and automatic batch-size reduction after CUDA OOM. It logs loss, epoch time, learning rate, gradient norms, positive/negative similarities, embedding-collapse diagnostics, and GPU peak memory when available. Validation uses a seeded sample of whole impressions, the fixed eligible catalogue, and the Phase 2A history-exclusion and popularity-fallback rules. Best checkpoints are selected by validation subset micro all-positive Recall@500, then Recall@100; early stopping has patience two. Checkpoints include optimizer/scaler state for `--resume`.

The CPU run trained the base configuration for **seven full epochs** with **186,731 examples per epoch**, then stopped after two non-improving epochs. The best checkpoint is epoch 5: subset all-positive Recall@100 **1.069%** and Recall@500 **3.143%**. One full epoch each tested eight negatives at temperature 0.1 and four negatives at temperature 0.2; both had lower one-epoch Recall@500 than base epoch 1. The 8-negative/0.2 combination was skipped. See [the training report](reports/neural/training_report.md) for exact losses, durations, monitoring, resource limits, and commands. `artifacts/two_tower/training/base/` holds best/latest weights, learned article embeddings and ID mapping; `reports/neural/base/` holds training logs and curves. `python scripts/verify_trained_two_tower.py` verifies checkpoint reload, deterministic inference, user-independent article embeddings, and empty-history fallback.

The full validation set and reserved MIND dev test were not evaluated in Phase 3B. Comprehensive retrieval evaluation followed in Phase 3C. Dot-product scores are similarities, not calibrated click probabilities; FAISS, ranking, and frontend work remain out of scope.

## Phase 3C exact two-tower evaluation

Run `python -m pulserank.evaluate_two_tower --batch-size 64`, then `python scripts/execute_two_tower_evaluation_notebook.py` to reproduce full temporal-validation metrics and execute `notebooks/04_two_tower_evaluation.ipynb` without kernel sockets. Set `$env:PYTHONPATH=(Resolve-Path src).Path` in PowerShell first if the package is not installed. The evaluator loads the frozen epoch-5 best checkpoint, checks cached article embeddings and ID mappings, and searches the fixed 47,367-article eligible catalogue with batched exact dot products. It excludes every article in each original pre-impression history, uses the selected popularity fallback for empty histories, and never materializes a full impression-by-article score matrix.

On all 31,393 validation impressions, the two-tower reaches **1.363% all-positive micro Recall@100**, **3.570% Recall@500**, and **6.663% / 22.602%** catalogue coverage at K=100/500. The selected smoothed-CTR popularity baseline reaches **3.388% / 8.893%** recall and **0.215% / 1.066%** coverage. Two-tower recall is lower, while coverage is broader than popularity and narrower than selected content retrieval. The original MIND dev test remains reserved. See [the Phase 3C report](reports/neural/phase_3c_report.md) for all metric denominators, comparisons, latency scope, embedding diagnostics, segments, failure examples and limitations. Generated CSV, JSON and charts are under `reports/neural/evaluation/`.

## Phase 4A FAISS indexing

Install the optional CPU dependencies with `pip install '.[faiss,dev]'` (or `python -m pip install faiss-cpu psutil` when using `PYTHONPATH=src`). This project uses CPU FAISS; the tested local environment is Python 3.11 on Windows with `faiss-cpu` 1.16.1 and NumPy 2.2.6. A compatible Windows wheel was available for this setup. If installation reports no compatible wheel, check the Python architecture and version, and use a matching Linux or Windows environment; do not substitute a different embedding catalogue.

Set `$env:PYTHONPATH=(Resolve-Path src).Path` in PowerShell when the package is not installed. Build the fixed validation-catalogue indexes with `python -m pulserank.faiss_index --kind flat` and `python -m pulserank.faiss_index --kind hnsw --m 16 --ef-construction 100 --ef-search 600`. Run `python -m pulserank.benchmark_faiss --m 16 --ef-construction 100 --ef-search 600 1200`, `python scripts/measure_faiss_memory.py`, and `python scripts/execute_faiss_notebook.py` to reproduce benchmarks, memory measurements, and `notebooks/05_faiss_retrieval.ipynb`. HNSW increases efSearch when necessary to fill K after exclusions. The benchmark rebuilds the indexes from the frozen Phase 3C epoch-5 checkpoint embeddings, checks article IDs and preprocessing compatibility, and uses all temporal-validation impressions. The original MIND dev test remains reserved.

Use `python -m pulserank.faiss_recommend --index artifacts/faiss/flat --k 10 --history N1 N2` for impression-history inference, or pass `--embedding-file user.npy` for an already normalized 64-D user vector. The API returns eligible article IDs and scores, adaptively fetching additional neighbors after history filtering. Scores are cosine similarities except for empty or unusable histories, where the output marks the selected smoothed-CTR popularity fallback. Loading rejects indexes whose checkpoint, features, embeddings, ID mapping or eligible catalogue differs from the persisted fingerprints. See [the Phase 4A report](reports/faiss/phase_4a_report.md) for measured search accuracy, recall, latency, index size and limits.

The actual full-validation run found **99.296% / 99.491% ANN overlap at K=500** for HNSW efSearch 600 / 1200. FlatIP matched Phase 3C's full-validation recall and coverage at every K. Warm p50 search was **1.892 ms** for FlatIP versus **3.047 / 2.948 ms** for HNSW, so **FlatIP was selected** for this catalogue. The FAISS benchmark and memory script save reproducible CSV, JSON and charts under `reports/faiss/`; the original MIND dev test was not evaluated.

## Phase 4B multi-source candidate retrieval

Run `python -m pulserank.evaluate_multisource --batch-size 32` to evaluate the selected smoothed-CTR popularity, 0.75/0.25 weighted content, and frozen epoch-5 two-tower with the selected FAISS FlatIP index. The command uses the fixed validation eligible catalogue and original per-impression history exclusion. It evaluates five allocation ratios at final budgets K=100, 200 and 500, selecting by validation all-positive micro Recall@500. Run `python scripts/execute_multisource_notebook.py` to execute `notebooks/06_multisource_retrieval.ipynb` without kernel sockets. Set `$env:PYTHONPATH=(Resolve-Path src).Path` in PowerShell first when the package is not installed.

Inference with `python -m pulserank.multisource --allocation pop50_content30_neural20 --k 100 --history N1 N2` returns article metadata, separate source membership flags, ranks and scores, and deduplication/backfill diagnostics. Largest-remainder quota rounding is deterministic; source-order initial merging and round-robin backfill never exceed the budget. Empty or unusable histories use the selected popularity fallback. Source scores retain their own meanings and are never combined as raw numbers. Generated metrics, diagnostics, provenance hashes and plots are in `reports/multisource/`; see [the Phase 4B report](reports/multisource/phase_4b_report.md). The reserved original MIND dev test remains untouched.

The full validation run selected **70% popularity / 20% content / 10% neural** by all-positive micro Recall@500: **9.689%**, versus **8.893%** for 100% popularity. Catalogue coverage at K=500 was **91.196%** versus **1.066%**. The selected mix's warm component-sum p50 latency was **8.045 ms** per impression versus **0.563 ms** for popularity alone. The 100% popularity rows reproduced the preserved Phase 2A metrics, all candidate budgets were filled, all three notebook code cells executed, and the full test suite passed **41 tests**. See the report for the nonuniform K=200 trade-off and complete denominators.

## Phase 5A ranking feature preparation

Run `python -m pulserank.ranking_features` after the Phase 1C and Phase 2B artifacts exist. It writes `data/processed/ranking/{train,validation}/{features,groups}.parquet`, `data/processed/ranking/feature_schema.json`, and the frozen temporal-train state under `artifacts/ranking/`. Run `python scripts/validate_ranking.py` to verify candidate order, labels and complete impression groups; run `python scripts/execute_ranking_notebook.py` to execute `notebooks/07_ranking_features.ipynb` without kernel sockets. Set `$env:PYTHONPATH=(Resolve-Path src).Path` first in PowerShell when the package is not installed.

The builder uses every **logged exposed candidate**, independent of retrieval outputs. For each training timestamp group it computes features from strictly earlier exposure and click groups, then commits the complete current group. Validation keeps those counts and first-observation times frozen at the train cutoff. The original per-impression history supplies text and category features; frozen Phase 2B transforms encode metadata for newly seen articles without refitting. Article ID, impression key, timestamp, position and label are retained for grouping and audit but are excluded from future model inputs. Unknown articles have explicit defaults and missing flags. Category/subcategory strings remain categorical inputs for a later train-only encoder. First observation is not publication time.

The measured output has **4,579,191 train candidates in 125,572 impressions** and **1,264,253 validation candidates in 31,393 impressions**, matching Phase 1C exactly. The complete test suite passed **46 tests**, all saved groups passed the independent validator, and a real validation group matched serving-time feature construction. See [the Phase 5A report](reports/ranking/phase_5a_report.md) and `reports/ranking/summary.json` for class balance, missingness, feature distributions and temporal limitations. The reserved final test set was not evaluated and no ranker was trained.

## Phase 5B pointwise logistic ranking

Run `python -m pulserank.train_logistic_ranker --epochs 2 --batch-size 50000` after Phase 5A, then `python scripts/execute_logistic_notebook.py` and `python -m pytest -q`. Set `$env:PYTHONPATH=(Resolve-Path src).Path` first if the package is not installed. The trainer streams all logged temporal-train candidate rows, fits scaling and one-hot categories on train only, optimizes unweighted logistic loss with L2 regularization, and chooses from three regularization strengths by temporal-validation log loss. It stores the selected ranker at `artifacts/ranking/logistic/`; `LogisticRanker.load(...).predict_proba(feature_rows)` scores newly retrieved candidates built with the Phase 5A serving feature builder. IDs, timestamps, positions and labels never enter the model matrix.

The selected alpha was **1e-6**. On all **1,264,253** validation candidates, logistic reached **0.162924 log loss**, **0.596572 ROC-AUC**, **0.064497 PR-AUC** and **0.037097 Brier score**. Its logged-impression **NDCG@10 was 0.331407**, above historical smoothed CTR (**0.305381**) but below weighted content (**0.365705**). Historical CTR had lower log loss (**0.161300**), and reliability bins show logistic overconfidence. These results compare scoring on the original **31,393 logged impression groups**, separate from full-catalogue retrieval. The three-cell notebook executed and the full test suite passed **50 tests**. See [the Phase 5B report](reports/ranking/phase_5b_report.md) for all metrics, calibration, segment and coefficient analysis, and limits. The reserved final MIND dev test was not evaluated.

## Phase 5C LightGBM pointwise ranking

Install the `ranking` extra or LightGBM 4.0+, then run `python -m pulserank.train_lightgbm_ranker`, `python scripts/analyze_lightgbm_interactions.py`, `python scripts/execute_lightgbm_notebook.py`, and `python -m pytest -q`. Set `$env:PYTHONPATH=(Resolve-Path src).Path` in PowerShell if the package is not installed. The trainer consumes the same Phase 5A features and original impression groups as Phase 5B, fits categorical codes on temporal train only, and selects a binary LightGBM model by validation NDCG@10. `LightGBMRanker.load(Path('artifacts/ranking/lightgbm'), Path('data/processed/ranking/feature_schema.json')).predict_proba(feature_rows)` scores arbitrary Phase 5A feature rows.

The selected 31-leaf model stopped at iteration **184**. Its temporal-validation **NDCG@10 is 0.391491**, versus **0.365705** for weighted content and **0.331407** for logistic. Pointwise log loss is **0.154328**; ROC-AUC **0.683297**, PR-AUC **0.090294**, and Brier **0.036099**. The complete suite passed **47 tests with 1 skipped**, and the three-cell notebook executed. See [the Phase 5C report](reports/ranking/phase_5c_report.md) for all rankings, calibration, importance, segments, latency, and limitations. The reserved final MIND dev test was not evaluated.

## Phase 5D LambdaMART learning to rank

Run `python -m pulserank.train_lambdamart_ranker`, then `python scripts/analyze_lambdamart.py`, `python scripts/verify_lambdamart_ndcg.py`, `python scripts/execute_lambdamart_notebook.py`, and `python -m pytest -q`. Set `$env:PYTHONPATH=(Resolve-Path src).Path` first if the package is not installed. The trainer uses Phase 5A's train-fitted features and intact original impression groups. It trains LightGBM with the `lambdarank` objective, binary gains, top-ten-oriented truncation and validation NDCG@10 early stopping. `LambdaMARTRanker.load(Path('artifacts/ranking/lambdamart'), Path('data/processed/ranking/feature_schema.json')).predict_scores(feature_rows)` scores Phase 5A feature rows for arbitrary retrieved candidates. Scores are for ordering and are not click probabilities.

The selected 31-leaf model stopped at iteration **97**. On **31,393** logged validation impressions, NDCG@10 was **0.392117**, versus **0.391491** for pointwise LightGBM. LambdaMART improved NDCG@5 and MRR slightly but had lower group AUC and Precision@10. LightGBM built-in NDCG differs slightly because it resolves tied scores by original row order; the existing comparison evaluator resolves them by article ID. The replay verified the built-in metric exactly. The three-cell notebook executed and the full suite passed **53 tests with 1 optional FAISS test skipped**. See [the Phase 5D report](reports/ranking/phase_5d_report.md) for metrics, comparisons, segments, examples and latency. The reserved final MIND dev test was not evaluated.

## Phase 5E selection and Phase 6 diversity-aware re-ranking

Run `python -m pulserank.evaluate_reranking`, `python scripts/analyze_retrieved_reranking.py`, `python scripts/execute_reranking_notebook.py`, and `python -m pytest -q` after the existing ranking and retrieval artifacts are present. Set `$env:PYTHONPATH=(Resolve-Path src).Path` if the package is not installed. The evaluator selects the highest NDCG@10 saved ranker, measures relevance-only, MMR (lambda 1.0, .85, .70, .50), and category caps (2 or 3), and writes metrics under `reports/reranking/`. `FinalFeedService` composes the existing retriever, Phase 5A serving features, LambdaMART and `FeedReranker` for 10 or 20 article feeds.

LambdaMART is the primary ranker by logged validation NDCG@10 (**0.392117**). **MMR lambda .85** is the selected feed policy: ILD@10 improved from **0.990996** to **0.992385**, while NDCG@10 moved to **0.392056** (−0.016% relative). A separate label-free audit of 64 actual multi-source retrieved lists found ILD@10 **0.958867** versus **0.928272** for relevance-only; it did not estimate clicks. The [Phase 6 report](reports/reranking/phase_6_report.md) contains all trade-offs, category and long-tail measures, latency, and examples. No existing model was retrained and the reserved final MIND dev test was not evaluated.

## Phase 7 final held-out evaluation

The [frozen configuration](reports/final/frozen_configuration.json) was recorded before using original MIND dev click labels. It fixes the selected source models, test FlatIP expansion, 70/20/10 K=500 retrieval, LambdaMART, MMR .85, feed sizes 10/20 and ablation quotas. For a fresh final evaluation, run `python scripts/freeze_phase7.py` before reading test outcomes. Prepare the test catalogue with `python -c "from pulserank.final_catalogue import prepare; print(prepare())"`, then run `python -m pulserank.prepare_final_ranking`, `python scripts/validate_final_ranking.py`, `python -m pulserank.evaluate_final_logged`, `python -m pulserank.evaluate_final_logged_rerank`, `python -m pulserank.evaluate_final_pipeline`, `python scripts/benchmark_final_full.py`, `python scripts/audit_final_eligibility.py`, `python scripts/finalize_phase7.py`, `python scripts/execute_final_notebook.py`, and `python -m pytest -q`. Set `$env:PYTHONPATH=(Resolve-Path src).Path` first if needed. The expensive retrieval and generated-feed run uses the manifest's fixed 2,048-impression sample; logged ranking and re-ranking cover all 73,152 test impressions.

On held-out logged candidates, pointwise LightGBM reached **0.411463 NDCG@10**, ahead of the frozen LambdaMART choice at **0.408699**. The configuration was not changed. On the fixed retrieval sample, the full system reached **0.033323 all-positive Recall@500** and generated-feed observed-click recall **0.003772 @10 / 0.007545 @20**. These are judgments from original exposed clicks only; unexposed retrieved articles remain unjudged. The [Phase 7 report](reports/final/phase_7_report.md) includes eligibility, all metrics, ablations, latency, failure cases and limitations. No online CTR improvement is claimed.

## Phase 8 local FastAPI backend

Install `python -m pip install -e ".[backend]"` and start locally with `python -m uvicorn backend.app:app --host 127.0.0.1 --port 8000`. The API serves the frozen Phase 7 70/20/10 retriever, 500 candidates, LambdaMART ranker, and MMR 0.85 policy with 20 articles by default. It loads existing artifacts once at startup and checks their versions. The article catalogue is historical research news, not live news.

Anonymous HttpOnly cookie sessions and click histories persist in local SQLite with a rolling 30-day inactivity limit. Returned articles, confirmed exposures and clicks are stored separately. Onboarding category preferences, history, reset, article search, related articles, analytics, health and OpenAPI are available. The service binds to loopback and rejects nonlocal clients. See [backend contracts and startup guide](backend/README.md) and the [Phase 8 report](reports/backend/phase_8_report.md). The local API benchmark is in [api_latency.json](reports/backend/api_latency.json).

## Phase 9 React frontend

GoodNews — **Personalized Neural News Discovery** — now has a local React, Vite and TypeScript interface with the tagline **Discover what matters to you.** Start the backend and frontend in separate terminals:

The GitHub repository contains source code, notebooks and aggregate reports. Restricted MIND archives, generated tables, fitted model artifacts, live SQLite files and article-content screenshots stay in the original local workspace. A fresh clone needs licensed MIND data and regenerated frozen artifacts before the recommendation API can become ready. Use this workspace for an immediate local check, or follow the earlier phase instructions to rebuild artifacts from your own permitted MIND copy.

```powershell
python -m pip install -e ".[backend]"
python -m uvicorn backend.app:app --host 127.0.0.1 --port 8000
```

```powershell
cd frontend
npm ci
npm run dev
```

Open `http://127.0.0.1:5173`. The frontend uses the actual cookie-based FastAPI service at `http://127.0.0.1:8000` by default; set `VITE_API_BASE_URL` for another local backend URL. The For You feed, onboarding, discovery, article details, reading history, reset, light/dark themes and offline Insights dashboard are implemented. Confirmed exposures use article visibility, and clicks carry the backend's impression ID. The catalogue is historical research news, not live coverage. See [frontend setup and behavior](frontend/README.md), the [Phase 9 report](reports/frontend/phase_9_report.md), and local screenshots under `reports/frontend/`. No public deployment or model retraining was performed.
