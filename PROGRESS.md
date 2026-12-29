# Progress

- [x] Phase 1A repository structure and Python package
- [x] Official MIND-small download, offline archive support and raw preservation
- [x] Train/dev TSV parsing, validation and split-specific Parquet schemas
- [x] Ingestion summary implementation and parser tests
- [x] Actual dataset ingestion and measured summary
- [x] Phase 1B training-only behavioral EDA, dev structural checks, notebook and reports
- [x] Phase 1C temporal train/validation split, reserved test, eligibility audit and leakage tests
- [x] Phase 2A train-only popularity baselines, validation retrieval comparison and executed notebook
- [x] Phase 2B train-fitted sparse content retrieval, validation comparison and executed notebook
- [x] Planned Phase 2C comparison and failure-analysis requirements satisfied by Phase 2B results
- [x] Phase 3A train-only compact features, sampled examples, two-tower architecture and smoke validation
- [x] Phase 3B two-tower training, subset validation checkpointing, limited experiments and resume verification
- [x] Phase 3C frozen two-tower exact full-validation retrieval evaluation and comparison
- [x] Phase 4A CPU FAISS FlatIP/HNSW indexing and retrieval benchmarking
- [x] Phase 4B multi-source candidate retrieval and temporal-validation comparison
- [x] Phase 5A point-in-time logged-candidate ranking feature preparation
- [x] Phase 5B train-only preprocessed pointwise logistic ranking and logged-impression validation
- [x] Phase 5C train-fitted LightGBM pointwise ranking and logged-impression validation
- [x] Phase 5D LambdaMART learning to rank with intact impression groups
- [x] Phase 5E final ranker selection by logged validation NDCG@10
- [x] Phase 6 diversity-aware re-ranking on logged and label-free retrieved candidates
- [x] Phase 7 frozen held-out evaluation and predefined ablations
- [x] Later phases: learning-to-rank models, API, UI and deployment

## Validation results

`python -m pytest -q`: 9 passed. Both supplied archives were replaced with valid ZIP files. `python -m pulserank.ingest` completed, and Parquet row counts match `data/processed/ingestion_summary.json` for both splits.

| Split | Users | Articles | Impressions | Candidates | Clicks | CTR | Empty histories | Missing abstracts | Validation problems |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Train | 50,000 | 51,282 | 156,965 | 5,843,444 | 236,344 | 4.0446% | 3,238 | 2,666 | 0 |
| Dev | 50,000 | 42,416 | 73,152 | 2,740,998 | 111,383 | 4.0636% | 2,214 | 2,021 | 0 |

All other counted missing metadata fields, missing history/candidate metadata and duplicate news rows were zero in both splits. A normal editable install still requires `wheel` to be available to pip in this environment; ingestion ran with `PYTHONPATH=src`.

## Phase 1B validation

`python scripts/execute_notebook.py` executed all 5 notebook code cells. Jupyter kernel execution stalled under this environment's socket restrictions, so the in-process runner was used. `python -m pytest -q`: 9 passed. EDA train impression, exposure and click totals match a direct pass over `data/raw/train/behaviors.tsv`, and Parquet impression counts match the ingestion summary. Results and implications are in `reports/eda/findings.md`; machine-readable statistics and charts are in `reports/eda/`.

## Phase 1C validation

`python -m pulserank.temporal` completed. `python scripts/validate_temporal.py` verified all 230,117 impression groups, their 8,584,442 candidate rows, source key coverage and chronology. No chronology violations were found. `python -m pytest -q`: 14 passed after adding temporal and leakage tests.

| Partition | Impressions | Users | Candidates | Clicks | Time range |
| --- | ---: | ---: | ---: | ---: | --- |
| Train | 125,572 | 45,848 | 4,579,191 | 187,856 | 2019-11-09 00:00:19 to 2019-11-13 20:36:19 |
| Validation | 31,393 | 20,711 | 1,264,253 | 48,488 | 2019-11-13 20:36:26 to 2019-11-14 23:59:13 |
| Test (original dev) | 73,152 | 50,000 | 2,740,998 | Not analyzed | 2019-11-15 00:00:01 to 2019-11-15 23:58:03 |

Observation-based eligibility covers 30,539 / 48,488 validation positives (62.98%). Test candidate eligibility is 2,192,071 / 2,740,998 (79.97%), without reading test labels for metrics. See `data/processed/temporal/split_metadata.json` for cutoff rules and counts. First observation cannot establish true article publication or availability time.

## Phase 2A validation

`python -m pulserank.baseline` and `python scripts/execute_popularity_notebook.py` completed; all 3 notebook code cells executed. Fitted count totals match Phase 1C temporal train. Independent validation counts match the evaluator: 48,488 all positives, 30,319 eligible after history exclusion, and 10,185 impressions without eligible positives. The reserved test was not evaluated. `python -m pytest -q`: 18 passed at implementation time.

Bayesian-smoothed CTR with alpha 100 was selected by validation micro all-positive Recall@100. Its micro eligible Recall@100 is 5.419% and micro all-positive Recall@100 is 3.388%. At K=500 they are 14.222% and 8.893%. See `reports/baselines/findings.md`, `retrieval_metrics.csv`, `alpha_tuning.csv`, plots and `selection.json` for full comparisons. The validation score was also used for selection, so it may be optimistic; final test remains reserved.

## Phase 2B validation

`python -m pulserank.content_baseline` completed on temporal validation only. `notebooks/03_content_based.ipynb` executed all 3 code cells using the in-process runner. The train-fitted article artifact contains 47,367 articles, 30,000 TF-IDF terms and 278 category dimensions. Validation uses the same 48,488 all positives and 30,319 history-adjusted eligible positives as Phase 2A. The selected text/category weight is 0.75/0.25 by validation micro all-positive Recall@100. The complete test suite passed (22 tests).

| Model | Eligible micro Recall@100 | All-positive micro Recall@100 | Catalogue coverage @100 |
| --- | ---: | ---: | ---: |
| Text cosine | 3.051% | 1.908% | 91.918% |
| Category affinity | 1.263% | 0.790% | 19.349% |
| Weighted 0.75/0.25 | 3.196% | 1.998% | 90.534% |
| Phase 2A smoothed CTR | 5.419% | 3.388% | 0.215% |

The selected content model used popularity fallback for 801 empty-history validation impressions, and retrieved 58 of 1,118 eligible clicked articles with missing abstracts at K=100. See `reports/content/findings.md` and `analysis.json` for history groups, personalized examples, failure analysis and limitations. The original MIND dev test was not evaluated.

## Phase 3A validation

`python -m pulserank.neural_data` prepared **47,367** known article rows plus a zero padding row. Its train-fitted SVD text projection has **128 dimensions** and is concatenated with **278** category/subcategory dimensions. The sparse original TF-IDF matrix was not densified. From **125,572** temporal-training impressions and **187,856** positive occurrences, preparation produced **186,731** examples with **706,290** sampled exposed negatives. It discarded **1,119** positives already in history and **6** without a usable negative; **2,437** impressions had empty original histories. Seed 42, a maximum 50 recent history IDs and up to four negatives per positive were used.

`python scripts/validate_two_tower.py` verified real-batch logits `[32, 5]`, independent `[32, 64]` embeddings and nonzero gradients in both towers. A two-example synthetic-only overfit check reduced loss from **0.8262** to **0.000236** in 80 steps. The model has **137,216** trainable parameters and a **73.36 MiB** frozen article feature table. CUDA was unavailable in this environment, so GPU runtime was not measured. The full suite passed **28 tests**. See `reports/neural/architecture.md` and `architecture_validation.json`. No full MIND training, FAISS, ranking or final-test evaluation was performed.

## Phase 3B validation

Base training ran **seven full CPU epochs** on temporal train (186,731 examples and 1,459 steps each), resuming after epochs 2 and 3. Patience-two early stopping triggered after epochs 6 and 7 failed to improve. Epoch **5** is best by fixed-subset validation micro all-positive Recall@500: **3.143%** (Recall@100 **1.069%**). Mean training loss fell from **1.3566** in epoch 1 to **1.2556** in epoch 7; train loops totaled **725.19 seconds**, excluding preparation and validation. No NaN/Inf or embedding-collapse warning occurred. The full validation set and original MIND dev were not evaluated.

One-epoch full-training comparisons used eight negatives at temperature 0.1 (**1.823%** subset Recall@500) and four negatives at temperature 0.2 (**1.760%**). Base epoch 1 reached **2.137%** on the same subset. The eight-negative/0.2 combination was skipped for compute budget. Checkpoint reload reproduced saved **47,367 Ã— 64** article embeddings; repeated inference was deterministic, article embeddings were user-independent, and both towers changed from initialization. Logs, curves, checkpoint metrics, hardware limits, and reproduction commands are in `reports/neural/training_report.md`. The full suite passed **30 tests**.

## Phase 3C validation

The frozen epoch-5 best checkpoint and its 47,367 x 64 cached embeddings passed ID-map, dimension, norm and saved-versus-recomputed checks. Exact batched retrieval evaluated all **31,393** temporal-validation impressions. There were **48,488** clicked candidates and **30,319** history-adjusted eligible positives (62.529% coverage); the reserved original MIND dev test was not evaluated. Two-tower all-positive micro Recall@100/@500 was **1.363% / 3.570%**, eligible micro recall **2.180% / 5.709%**, and catalogue coverage **6.663% / 22.602%**. Selected smoothed CTR remained stronger on recall (**3.388% / 8.893%** all-positive), while the two-tower covered more distinct articles. Warm CPU batched retrieval p50/p95 was **0.927 / 1.687 ms per impression** for top-500 IDs. Three notebook code cells executed in process; the full suite passed **32 tests**. See `reports/neural/phase_3c_report.md`, `reports/neural/evaluation/` and `notebooks/04_two_tower_evaluation.ipynb` for metrics, plots, segments, embedding diagnostics and limitations.

## Phase 4A validation

CPU FAISS 1.16.1 indexed the frozen Phase 3C epoch-5, 47,367 x 64 normalized article embeddings. FlatIP and HNSW (M=16, efConstruction=100; efSearch 600 and 1200) were benchmarked on all **31,393** temporal-validation impressions. FlatIP reproduced Phase 3C full-validation recall and coverage at K=10, 50, 100, 200 and 500. HNSW ANN neighbor overlap at K=500 was **99.296% / 99.491%** for efSearch 600 / 1200 on 30,592 neural-query impressions. FlatIP's warm search p50/p95 was **1.892/2.604 ms**, versus **3.047/4.983 ms** and **2.948/5.069 ms** for HNSW. FlatIP was selected because neither HNSW configuration improved latency. Serialized indexes occupy **12.13 MB** (FlatIP) and **18.96 MB** (HNSW); isolated load RSS increases were **12.24 MB** and **19.19 MB**. A 1,024-query exact agreement check found maximum score difference **4.77e-7**, 1 top-500 membership difference, and 268 strict-order differences due to float32 near ties. The first benchmark final JSON write failed on a NumPy integer; the serializer was fixed and the saved full-pass metrics finalized without rerunning retrieval. Three notebook cells executed; the full suite passed **37 tests**. The reserved original MIND dev test was not evaluated. See `reports/faiss/phase_4a_report.md`, `reports/faiss/` and `notebooks/05_faiss_retrieval.ipynb`.


## Phase 4B validation

Frozen selected smoothed-CTR, weighted 0.75/0.25 content and epoch-5 two-tower/FAISS FlatIP sources were evaluated on all **31,393** temporal-validation impressions for five allocations at K=100, 200 and 500. The 100% popularity allocation reproduced the Phase 2A baseline at each K. The selected **70/20/10 popularity/content/neural** allocation reached **9.689% all-positive micro Recall@500** and **15.495% eligible micro Recall@500**, versus **8.893% / 14.222%** for popularity alone. It found **386 additional** clicked candidates and covered **91.196%** of the eligible catalogue versus **1.066%** for popularity. Its warm component-sum latency p50/p95 was **8.045/13.535 ms** versus **0.563/1.294 ms** for popularity alone. It was not the best allocation at K=200. Initial quota duplicate rate for the selected K=500 configuration was **3.228%**; deterministic backfill filled every slot, with no impression shortfall. The notebook executed three code cells and the full suite passed **41 tests**. See `reports/multisource/phase_4b_report.md`, metrics/diagnostics CSVs, provenance JSON and charts. The reserved original MIND dev test was not evaluated.

## Phase 5A validation

`python -m pulserank.ranking_features` created logged-candidate ranking tables with **125,572 train groups / 4,579,191 rows / 187,856 clicks** and **31,393 validation groups / 1,264,253 rows / 48,488 clicks**. Exposure and click features for train use strictly earlier complete timestamp groups; validation uses only frozen train-cutoff counts and first observations. The predetermined initial CTR prior is 0.04, with alpha 100; the frozen state contains 47,367 observed articles. Phase 2B's 47,367 train-fitted article vectors were reused, and 3,915 additional news metadata rows were transformed without refitting. Missing prior observation affects 15,825 train candidate rows and 375,506 validation rows; missing article metadata affects none. `scripts/validate_ranking.py` checked every saved group, candidate position and label. A real 21-candidate validation group matched serving-time features; all three notebook code cells executed. The complete suite passed **46 tests**. See `reports/ranking/phase_5a_report.md`, `reports/ranking/summary.json`, `data/processed/ranking/feature_schema.json` and the charts. No ranker was trained and original MIND dev final-test outcomes were not evaluated.

## Phase 5B validation

The train-only scaler and category encoder produced **243 features**. Two streamed epochs each covered **4,579,191** temporal-train candidates; the selected L2 alpha was **1e-6** by temporal-validation log loss. All **1,264,253** logged validation candidates and **31,393** complete groups were scored. Logistic log loss was **0.162924**, ROC-AUC **0.596572**, PR-AUC **0.064497** and Brier **0.037097**. Logged-impression NDCG@10 was **0.331407**, above historical smoothed CTR (**0.305381**) but below weighted content (**0.365705**). Historical CTR had lower log loss (**0.161300**), and logistic was overconfident in validation reliability bins. The saved ranker loaded and produced deterministic matching predictions; `notebooks/08_logistic_ranker.ipynb` executed all three code cells; the full suite passed **50 tests**. See `reports/ranking/phase_5b_report.md` and machine-readable outputs under `reports/ranking/`. Original MIND dev was not evaluated.

## Phase 5C validation

LightGBM 4.7.0 trained on all **4,579,191** temporal-train candidates with train-fitted categorical codes and native missing handling. A two-configuration search selected learning rate **0.05**, **31 leaves**, and **184** best iterations by validation NDCG@10. On all **1,264,253** logged validation candidates and **31,393** original groups, NDCG@10 was **0.391491**, MRR **0.355461**, group AUC **0.659737** and precision@10 **0.116234**. Pointwise log loss was **0.154328**, ROC-AUC **0.683297**, PR-AUC **0.090294**, and Brier **0.036099**. NDCG@10 improved **7.05%** relative to weighted content and **18.13%** to logistic. Saved-model reload predictions matched exactly; median warm scoring latency was **2.758/5.277 ms** for 100/500 candidates. The notebook executed three cells; the full suite passed **47 tests with 1 skipped** in this environment. See `reports/ranking/phase_5c_report.md` and the CSV, JSON and chart outputs. Original MIND dev was not evaluated.

## Phase 5D validation

LambdaMART trained on **125,572** contiguous temporal-train impressions and all **4,579,191** candidate rows, after verifying group sizes, keys, positions and binary labels. Every train and validation group contained positive-negative pairs. A two-configuration search selected learning rate **0.05**, **31 leaves**, and **97** iterations by validation NDCG@10, with label gains `[0,1]` and truncation level **13**. On **31,393** logged validation groups, NDCG@10 was **0.392117**, MRR **0.358563**, NDCG@5 **0.333136**, group AUC **0.654968**, Precision@5 **0.135302**, and Precision@10 **0.115320**. Relative NDCG@10 gain over pointwise LightGBM was **0.16%**. Built-in LightGBM NDCG@10 was **0.392026**; stable row-order tie replay reproduced it exactly, while the shared evaluator uses article-ID tie breaks. Saved-model scores matched on reload; median scoring latency was **2.804/4.189 ms** for 100/500 candidates. The notebook executed three cells; the full suite passed **53 tests with 1 skipped** (optional FAISS unavailable). See `reports/ranking/phase_5d_report.md`. Original MIND dev was not evaluated; no retrieval or re-ranking pipeline was changed.

## Phase 5E and Phase 6 validation

LambdaMART was retained as the primary ranker by original logged-validation NDCG@10 (**0.392117**), narrowly above pointwise LightGBM (**0.391491**). Re-ranking evaluated all **31,393** logged groups without changing candidate or click-label denominators. MMR lambda **0.85** was selected: ILD@10 rose **0.990996 → 0.992385**, with NDCG@10 **0.392117 → 0.392056** (−0.016% relative), under a 0.1% maximum relative NDCG-loss rule. Category caps of 2 or 3 increased category spread but cost 3.21% or 1.40% relative NDCG@10. A separate, label-free sample of **64 actual multi-source K=500 candidate lists** showed ILD@10 **0.928272 → 0.958867**, unique categories **2.391 → 2.703**, and lower long-tail share **0.330 → 0.281**. Selected MMR mean re-ranking latency on those 500-candidate lists was **9.208 ms**. The notebook executed and the complete test suite passed; see `reports/reranking/phase_6_report.md`. No model was retrained, no retrieval model was changed, and original MIND dev was not evaluated.

## Phase 7 held-out evaluation

The final manifest froze all source, ranking, re-ranking and ablation choices before original MIND dev labels were accessed. A separate test FlatIP index covers **51,282** fixed eligible articles after **3,915** new articles were transformed with frozen encoders and item-tower weights; original embeddings matched within **2.09e−7**. Ranking features were built for all **73,152** test impressions and **2,740,998** logged candidates without changing training feedback state or refitting preprocessing. Full-test eligible-positive coverage after history exclusion was **85,354 / 111,383 = 76.631%**.

All-impression logged test NDCG@10 was **0.408699** for frozen LambdaMART and **0.411463** for pointwise LightGBM; the configuration remained frozen. MMR .85 moved LambdaMART logged test NDCG@10 to **0.408075** and ILD@10 from **0.988891** to **0.990861**. Retrieval and end-to-end ablations used the predeclared **2,048-impression** sample: frozen multi-source all-positive micro Recall@500 was **0.033323**; generated-feed observed-click recall was **0.003772 @10 / 0.007545 @20**. Unexposed retrieved articles were not treated as negative feedback. Directly measured complete-service p50/p95/p99 was **75.847 / 126.410 / 188.919 ms** on CPU. The saved test ranking groups were independently checked against all original candidate IDs, positions and labels. The notebook executed three cells and the full suite passed **68 tests**. See `reports/final/phase_7_report.md`, the metrics and charts, and `notebooks/12_final_evaluation.ipynb`. No backend, frontend or online test was performed.

## Phase 8 local backend

FastAPI now loads and checks the frozen Phase 7 models and 51,282-article FlatIP catalogue once at startup. The local feed uses 70/20/10 retrieval at K=500, LambdaMART and MMR .85, returning 20 or 10 articles. SQLite stores cryptographically random anonymous sessions, rolling 30-day inactivity expiry, onboarding categories, returned impression articles, confirmed exposures, clicks and click histories. The backend renews active sessions, creates new ones for missing/expired feed cookies, rejects feedback from other sessions and supports reset and expiry cleanup. Search, category browsing, related articles, offline/live-separated analytics, health and OpenAPI are implemented. The server is loopback-only and no historical MIND user identity is exposed. No model was retrained or changed, and no frontend or public deployment was made.

Actual-model integration tests exercised cold-start and clicked-history retrieve → rank → MMR execution, events, session isolation, search, onboarding and startup readiness. The complete suite passed **75 tests**, up from 68 in Phase 7, with two dependency warnings and no skips. Warm in-process API benchmark p50/p95 was **56.358/77.953 ms** for empty-history feeds and **73.300/78.036 ms** for one-click feeds (30 sequential calls each). See `backend/README.md`, `reports/backend/phase_8_report.md` and `reports/backend/api_latency.json` for setup, contracts, measured latency and limits. The catalogue remains historical research news, not live news.

## Phase 9 local React frontend

GoodNews — Personalized Neural News Discovery now has a responsive React/Vite/TypeScript editorial site with For You, onboarding, search/category discovery, article details, reading history/reset, light/dark themes and a saved-metrics Insights dashboard. The dashboard separates full logged-test, fixed-sample test, validation and live counts and reports unfavorable held-out results without retuning. The FastAPI API gained current-session, frozen-popularity and saved validation/FAISS analytics responses. Actual feed cards send impression-bound exposure events only after 50% visibility; clicks update the anonymous SQLite history and shape later feeds. Historical MIND user IDs and unseen negative labels are not exposed or invented.

`npm run lint`, **4 frontend tests**, and `npm run build` passed. An actual local Chrome run verified cold start, onboarding, click-driven personalization, cookie persistence, reset, search, category pagination, Insights, dark theme and 390px mobile layouts with no horizontal overflow; **8 screenshots** and `reports/frontend/browser_verification.json` were saved locally. `npm audit` reported **0 vulnerabilities** after dependency updates. The complete Python suite passed **75 tests** with two existing dependency warnings and no skips. See `frontend/README.md` and `reports/frontend/phase_9_report.md`. No models were retrained and no public deployment was made.

## Phase 10 production readiness and deployment preparation

Actual-model deployment audit, 2026-12-29: the user reports permission for MIND portfolio use; specific grant wording and conditions remain unverified. A private 213,753,886-byte inference-only bundle passed frozen checksum checks and produced the same 20 feed IDs and model version as the full local artifact tree. Local frozen-model measurements were 772.5–792.7 MB RSS after load, 976.1–1,015.0 MB startup peak, and 784.8–806.5 MB inference peak, above Render's 512 MiB free limit. PostgreSQL session storage was implemented behind `DATABASE_URL` and passed disposable Neon test-branch checks for persistence, clicks, isolation, reset and expiry; SQLite remains the local default. No MIND artifacts or article metadata were uploaded, no paid resource was purchased, and no actual-model public deployment has occurred. See [feasibility report](reports/production/research_deployment_feasibility.md). This actual-model deployment request remains **incomplete**.

Public deployment update, 2026-12-29: [the synthetic demo](https://goodnews-synthetic-demo.onrender.com) is live on a free Render web service. Public `/health/ready` returned 200 with 30 fictional articles. A fresh anonymous API flow verified initial 20-article feed, onboarding, click feedback, changed recommendations, separate user sessions, analytics and reset. Headless Chrome verified first visit, article click, history across refresh, changed feed, synthetic Insights and 390px mobile without horizontal overflow or browser errors. The complete local Python suite passed 79 tests; frontend lint, 4 tests and production build passed. **Phase 10 public synthetic demo is deployed and verified**, with the free-tier limitation that SQLite sessions can be lost on spin down, restart or redeploy. The 30-day rolling cookie does not guarantee 30-day state retention on this host. The trained MIND research system remains private under licensing restrictions.

The frozen research backend and React frontend were verified again through a real local Chrome flow: cold start, onboarding, visible exposure attribution, click-driven personalization, persisted anonymous cookie/history, reset, search, pagination, analytics and 390 px mobile layout all passed. A separate **fictional synthetic demonstration** now runs without MIND data or model artifacts and passed its own browser flow; its two safe screenshots appear in the README. Backend startup still verifies the frozen artifact hashes. Explicit socket peer CIDRs, `/health/live` and `/health/ready`, non-root backend and frontend Dockerfiles, read-only research mounts, separate persistent SQLite volumes and loopback-only Compose configurations were added. No model was retrained or selected again.

Real loopback HTTP benchmarking on one Uvicorn worker measured complete 20-article cold-feed **p50/p95/p99 93.206/121.776/180.935 ms** across 60 sequential requests, versus **170.534/573.036/674.509 ms** across 40 requests with 10 concurrent clients; all completed. Server RSS was **757.2 MB ready / 769.3 MB after**, on 8 physical CPU cores and 16.87 GB RAM. The complete Python suite passed **79 tests** (4 more than Phase 9), 2 existing dependency warnings and 0 skips; frontend lint, **4 tests** and production build passed. Both Compose files parsed as YAML, but **Docker startup could not be run** because this machine and its WSL installation have no Docker CLI/engine and no passwordless system administration. See `reports/final_project_report.md`, `docs/deployment.md` and `reports/production/api_http_benchmark.json`.

Modal real-MIND production deployment, 2026-12-29: [goodnews-historical-research](https://happysaxena--goodnews-historical-research-web.us-east.modal.run) (`ap-WHd4VrNIT2PJR5ZFrKXBYS`) is live and verified with the private 213,753,886-byte frozen MIND inference bundle on Modal volume `goodnews-research-inference` and durable anonymous sessions on Neon PostgreSQL (`goodnews-neon` secret). The initial v1 deployment's HTTP 503 error was diagnosed via Modal logs as `ModuleNotFoundError: No module named 'matplotlib'` triggered by a top-level import from `pulserank.train_two_tower` in `src/pulserank/multisource.py`; additionally, `frontend/dist` needed a same-origin build (`VITE_API_BASE_URL="/"`). Moving `load_trained_retriever` inside `load_selected()` in `src/pulserank/multisource.py`, adding a regression test in `tests/test_multisource.py`, rebuilding `frontend/dist`, and redeploying (`modal deploy modal_research.py`) resolved the issue. Local verification passed **81 Python tests** (with 2 existing dependency warnings), frontend lint, **4 frontend tests**, and production build. Live Modal verification passed `/health/ready` (`200`, `catalogue_size: 51282`, `model_version: 545bc50a49199bee`, `index_version: 407b4a1c69e78a5d`, `historical_research_data: true`), 20-article multi-source + LambdaMART + MMR feeds, click-history personalization, session isolation, Neon persistence across reload, article search/details, offline analytics, reset, 390px mobile layout with zero horizontal overflow, and private-path checks. Total Modal compute cost through verification was `$0.00583084`. The separate Render synthetic demo (`https://goodnews-synthetic-demo.onrender.com`) remains unaffected and returned HTTP 200 (`catalogue_size: 30`, `synthetic-rules-v1`).
