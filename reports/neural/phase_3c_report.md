# Phase 3C: Comprehensive Two-Tower Retrieval Evaluation

## Scope and reproducibility

The **epoch-5 `best.pt` checkpoint** selected in Phase 3B was loaded in PyTorch evaluation mode. No weights, preprocessing transformations, or popularity counts were fitted or updated. Exact batched dot products searched the fixed **47,367-article** validation-eligible catalogue for each of **31,393 temporal-validation impressions**. The original MIND dev partition remained reserved and was not evaluated. The command was:

```powershell
$env:PYTHONPATH=(Resolve-Path src).Path
python -m pulserank.evaluate_two_tower --batch-size 64
python scripts/execute_two_tower_evaluation_notebook.py
python -m pytest -q
```

Checkpoint article IDs matched the copied training ID map and the fixed eligibility set. The cached **47,367 × 64** article embeddings matched freshly generated checkpoint embeddings to `1e-6`. Their norms ranged from **0.99999982 to 1.00000012**. The frozen feature table has **406** columns. One user vector was generated from each impression's original pre-impression history, with at most the latest 50 IDs used by the trained encoder. The complete original history was used for exclusion. All **801** empty-history impressions used the selected smoothed-CTR popularity fallback. Scoring was exact and processed in batches of 64; the full impression-by-article score matrix was never stored.

## Metric definitions

The validation file has **48,488** clicked candidate occurrences. The fixed eligibility pool and history exclusion leave **30,319** eligible clicked occurrences, or **62.529%**; **18,169** clicked occurrences are ineligible or already present in history. **10,185** impressions have no eligible positive. All-positive recall divides hits by every clicked candidate, counting unavailable and excluded positives as misses. Eligible recall divides hits by history-adjusted eligible clicked candidates. Micro recall pools numerators and denominators. Eligible macro recall averages impression recall over the **21,208** impressions with at least one eligible positive; all-positive macro recall averages over all **31,393** impressions. Catalogue coverage divides distinct recommended eligible IDs by 47,367. Unexposed articles were never labeled negative. These are full-catalogue retrieval results, separate from logged-candidate ranking.

The latency figures measure warm, batched top-500 ID retrieval, including user encoding, exact dot products, sorting, exclusion and fallback, divided by impressions in each batch. They exclude checkpoint loading, feature preprocessing, title lookup, metric accumulation and chart generation. The p50/p95 values are **0.927/1.687 ms per impression** on this CPU run. Prior baseline latency figures were recorded by their own implementations and runs; use them as indicative implementation measurements, not controlled hardware benchmarks.

## Full validation results

| K | Eligible micro | Eligible macro | All-positive micro | All-positive macro | Catalogue coverage | Distinct articles |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 10 | 0.538% | 0.547% | 0.336% | 0.326% | 1.085% | 514 |
| 50 | 1.464% | 1.487% | 0.916% | 0.908% | 3.906% | 1,850 |
| 100 | 2.180% | 2.188% | 1.363% | 1.328% | 6.663% | 3,156 |
| 200 | 3.222% | 3.159% | 2.015% | 1.921% | 11.495% | 5,445 |
| 500 | 5.709% | 5.535% | 3.570% | 3.365% | 22.602% | 10,706 |

These are full-validation measurements. The 1,024-impression checkpoint-selection subset in Phase 3B reported 3.143% all-positive Recall@500; it is a different sample and must not be reported as the full-validation result.

## Baseline comparison

All rows below use the same temporal-validation impressions, fixed eligible catalogue, full-history exclusion, and metric denominators. Phase 2 numbers are loaded from their preserved validation reports; no Phase 2 model was refitted.

| Model | All-positive R@100 | All-positive R@500 | Eligible R@100 | Eligible R@500 | Coverage @100 | Coverage @500 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Click count | 1.753% | 7.969% | 2.804% | 12.745% | 0.220% | 1.075% |
| Exposure count | 1.252% | 5.820% | 2.002% | 9.308% | 0.222% | 1.077% |
| Smoothed CTR (selected Phase 2A) | **3.388%** | **8.893%** | **5.419%** | **14.222%** | 0.215% | 1.066% |
| Text cosine | 1.908% | 5.016% | 3.051% | 8.021% | 91.918% | 99.960% |
| Category affinity | 0.790% | 3.081% | 1.263% | 4.928% | 19.349% | 50.588% |
| Weighted text/category (0.25 text) | 1.798% | 4.665% | 2.876% | 7.461% | 90.000% | 99.403% |
| Weighted text/category (0.50 text) | 1.941% | 5.012% | 3.104% | 8.015% | 90.014% | 99.609% |
| Weighted text/category (selected Phase 2B) | 1.998% | 5.373% | 3.196% | 8.592% | 90.534% | 99.854% |
| **Two-tower** | **1.363%** | **3.570%** | **2.180%** | **5.709%** | **6.663%** | **22.602%** |

Against selected smoothed CTR, the two-tower loses **2.025 percentage points** at R@100 (about **59.8% relative**) and **5.323 points** at R@500 (about **59.9% relative**). Its coverage is **6.448 points** higher at K=100 and **21.536 points** higher at K=500. Against the selected weighted content model, it loses **0.635 points** at R@100 and **1.803 points** at R@500; content has much broader coverage. The two-tower does not establish a recall improvement over the existing baselines.

Plots and complete micro/macro rows are in `reports/neural/evaluation/`: `recall_all.png`, `recall_eligible.png`, `coverage.png`, `recall_coverage_tradeoff.png`, `latency_comparison.png`, `comparison_metrics.csv`, and `two_tower_metrics.csv`.

## Embedding diagnostics

The mean coordinate variance across all article embeddings is **0.003081**, with near-unit norms. On a seeded 1,000-article sample, mean article-pair cosine similarity was **0.880** within a category and **0.781** across categories. A PCA view of that sample is saved as `embedding_pca.png`; this is descriptive, not evidence of clean category separation. For 1,000 eligible, nonhistory clicked candidates and 1,000 eligible, exposed unclicked candidates from validation impressions, mean user/article similarity was **0.532** versus **0.491**. These separately sampled groups are diagnostic only and do not estimate ranking AUC. `similarity_distributions.png` and five nearest-neighbor examples in `analysis.json` permit inspection. Norms, variance and sampled contrasts do not indicate complete embedding collapse, although the high within-category and across-category means show embeddings occupy a fairly narrow angular region.

## Segments and failures

| Original history length | Impressions | Eligible positives | Eligible micro R@100 | Eligible micro R@500 |
| --- | ---: | ---: | ---: | ---: |
| 0 (popularity fallback) | 801 | 791 | 6.700% | 16.941% |
| 1–5 | 4,599 | 3,567 | 1.654% | 4.906% |
| 6–20 | 10,788 | 9,185 | 2.275% | 5.879% |
| 21+ | 15,205 | 16,776 | 2.027% | 5.258% |

The fallback exceeds learned-history segments here; the cohorts differ, so this does not isolate the causal effect of fallback. In the bottom 80% of eligible articles by temporal-training exposure, **14,218** eligible validation positives occur, with **41** hits at K=100 and **327** at K=500 (0.288% and 2.300% recall). The top 1% exposure head has **2,459** eligible positives, with **33** and **106** hits (1.342% and 4.311%). At K=500, **78.256%** of recommendation slots go to the exposure-tail catalogue, yet tail positive recall remains low. This shows breadth does not by itself yield relevant long-tail discovery.

The **37.471%** of clicked candidates outside the fixed, history-adjusted eligible pool cannot be retrieved under this protocol. First observation in temporal train is an availability proxy, not publication time. `analysis.json` includes examples where the two-tower retrieves an eligible positive within top 100 and popularity misses, and the reverse. These examples are impression-local and contain no user IDs. They illustrate differing recommendations rather than a broad two-tower win.

## Limits and next work

The validation partition was already used for Phase 3B checkpoint selection and Phase 2 model choices, so comparisons can reflect selection on this same validation period. The final MIND dev test remains untouched. The current model uses only known-article metadata and has a fixed catalogue; it cannot recover positives whose prevalidation availability is unestablished. The CPU latency run does not estimate RTX 2050 performance. The Phase 3C work stops at exact retrieval and descriptive analysis; no FAISS index, ranker or frontend was built.

The notebook `notebooks/04_two_tower_evaluation.ipynb` was executed in process (three code cells) after the evaluation run. The complete test suite passed **32 tests**.
