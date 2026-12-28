# Phase 4B: Multi-Source Candidate Retrieval

## Scope and sources

Phase 4B combines three **frozen** retrieval sources on the fixed 47,367-article temporal-validation eligible catalogue: Phase 2A Bayesian-smoothed CTR (alpha 100), Phase 2B weighted content similarity (0.75 text, 0.25 category), and the Phase 3C epoch-5 two-tower searched with the Phase 4A selected FAISS `IndexFlatIP`. No model or preprocessing transformation was refitted. The original MIND dev final test was not evaluated.

The five requested allocations were evaluated at final candidate budgets **K=100, 200 and 500**: 100/0/0, 80/10/10, 70/20/10, 50/30/20, and 34/33/33 for popularity/content/neural. Largest-remainder rounding assigns integer quotas, with source order breaking equal fractional remainders. Each source independently retrieves up to 500 eligible IDs after excluding every article in the impression's original pre-impression click history. Initial quota lists merge in popularity, content, neural order. Duplicate IDs are removed; remaining slots are filled round-robin from each source's remaining ranked list. The output never exceeds K and reports any shortfall. Empty or unusable histories use selected smoothed CTR as the content/neural fallback.

Inference returns article ID, title, category and subcategory, membership flags, source ranks, source scores, score types, source count and the source that first admitted the candidate. Membership and ranks refer to each source's independent top-500 list. Popularity, weighted content and neural cosine scores retain separate meanings; no raw-score combination is used. `versions.json` pins the source selections, artifact hashes, FAISS index and split metadata.

## Metrics and denominators

The shared retrieval evaluator computes eligible and all-positive micro/macro Recall@K with the Phase 2A/3C denominators. **48,488** clicked candidate occurrences exist in temporal validation; **30,319** remain eligible after fixed-catalogue and history exclusion, and **10,185** impressions have no eligible positive. All-positive recall counts unavailable and history-excluded positives as misses. Eligible macro recall averages only impressions with at least one eligible positive. Catalogue coverage divides distinct recommended eligible IDs by 47,367. The exposure tail is the bottom 80% of eligible IDs by temporal-train exposure count, with ID tie-breaking; long-tail catalogue coverage divides distinct retrieved tail IDs by the tail size. Unexposed articles are never treated as negative feedback.

Duplicate candidate rate is the number of repeated article IDs across the three initial quota lists divided by their total raw slots, before backfill. Pairwise source overlap counts intersecting initial quota IDs and may double-count articles present in all three lists. A source's unique positive contribution counts eligible clicked IDs in its initial quota list that are absent from the other two initial quota lists. These source contributions describe retrieval pools, not causal uplift. Shortfalls and backfill sources are recorded separately.

Latency is measured per impression as the source retrieval components needed by that allocation plus its merge time. Sparse content profile computation and user-tower encoding are shared across each batch of 32 impressions and apportioned to those impressions. It is a warm component-sum estimate of end-to-end retrieval, excluding artifact loading, Parquet decoding and metric aggregation; configurations were evaluated in one shared pass rather than isolated processes. CPU timing may vary across runs.

## Full-validation comparison

All **31,393** temporal-validation impressions were evaluated at the same final candidate budget for each row. The 100% popularity configuration reproduces the Phase 2A selected smoothed-CTR micro recall and catalogue coverage at K=100, 200 and 500. Every configuration filled its entire candidate budget; no invalid, ineligible or previously clicked source item reached a final list.

| Allocation (pop/content/neural) | K | Eligible micro | All-positive micro | Catalogue coverage | Long-tail catalogue coverage | Latency p50 / p95 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 100/0/0 | 100 | 5.419% | 3.388% | 0.215% | 0.000% | 0.458 / 1.172 ms |
| 100/0/0 | 200 | 8.302% | 5.191% | 0.429% | 0.000% | 0.467 / 1.178 ms |
| 100/0/0 | 500 | 14.222% | 8.893% | 1.066% | 0.013% | 0.563 / 1.294 ms |
| 80/10/10 | 100 | 5.485% | 3.430% | 43.452% | 44.961% | 7.924 / 13.378 ms |
| 80/10/10 | 200 | 8.942% | **5.591%** | 59.058% | 60.515% | 7.947 / 13.411 ms |
| 80/10/10 | 500 | 14.733% | 9.213% | 80.060% | 81.094% | 8.042 / 13.531 ms |
| 70/20/10 | 100 | 5.825% | **3.642%** | 58.140% | 59.650% | 7.921 / 13.379 ms |
| 70/20/10 | 200 | 7.583% | 4.741% | 74.343% | 75.579% | 7.944 / 13.408 ms |
| **70/20/10** | **500** | **15.495%** | **9.689%** | **91.196%** | **91.766%** | **8.045 / 13.535 ms** |
| 50/30/20 | 100 | 4.700% | 2.939% | 67.752% | 69.184% | 7.924 / 13.382 ms |
| 50/30/20 | 200 | 7.932% | 4.960% | 82.855% | 83.828% | 7.950 / 13.424 ms |
| 50/30/20 | 500 | 15.241% | 9.530% | 95.467% | 95.793% | 8.062 / 13.556 ms |
| 34/33/33 | 100 | 4.842% | 3.028% | 70.199% | 71.602% | 7.927 / 13.389 ms |
| 34/33/33 | 200 | 7.724% | 4.830% | 84.812% | 85.660% | 7.954 / 13.418 ms |
| 34/33/33 | 500 | 12.774% | 7.988% | 96.327% | 96.617% | 8.067 / 13.565 ms |

At K=500, the selected 70/20/10 configuration has **15.495% eligible micro**, **15.256% eligible macro**, **9.689% all-positive micro**, and **9.373% all-positive macro** recall. The 100% popularity baseline has **14.222%**, **13.811%**, **8.893%**, and **8.512%**, respectively. Full micro and macro results for every allocation and K are in `retrieval_metrics.csv`.

The 70/20/10 configuration is selected by the specified **validation all-positive micro Recall@500** criterion. It retrieved **4,698** clicked candidates versus **4,312** for popularity alone: **386 more hits**, **+0.796 percentage points**, or **+8.95% relative recall**. Its catalogue coverage rises from **1.066% to 91.196%** at K=500. This allocation is not best at every budget: 80/10/10 leads at K=200, and 70/20/10 has lower K=200 recall than 100% popularity. The more balanced 34/33/33 allocation has the broadest K=500 coverage (96.327%) but lower clicked-positive recall (7.988%). The selected hybrid's p50 component-sum latency is about **14.3 times** popularity-only in this run (8.045 versus 0.563 ms). Broader reach and recall therefore carry a material retrieval-cost trade-off.

## Deduplication, source overlap and contribution

At K=500 for 70/20/10, the three initial quota pools contain **15,696,500** article slots across validation. **506,657** slots duplicate another initial quota article (**3.228%** duplicate rate); round-robin backfill fills exactly those slots, and **zero** impressions have a shortfall. Initial pairwise quota overlap totals **122,978** popularity/content, **336,261** popularity/neural, and **95,357** content/neural article occurrences. These are pooled across impressions, with three-source articles counted in multiple pairs. Backfill admitted **179,174** popularity, **168,821** content, and **158,662** neural articles.

Within initial quotas at K=500, **3,362** eligible clicked articles are unique to popularity, **724** unique to content, and **16** unique to neural; overlapping quota articles and backfill account for other final hits. The neural source adds little exclusive clicked-positive coverage under this selected quota, consistent with its weaker standalone Phase 3C recall. These counts describe source membership in logged validation impressions; they do not isolate a source's causal contribution. `source_diagnostics.csv` provides the same audit for every allocation and budget. Empty-history impressions use the common popularity fallback, which increases source overlap in that segment.

Charts `recall_all.png`, `recall_eligible.png`, `coverage.png` and `latency.png` show the budget trade-offs. `example_recommendations.json` records a personalized top-10 result with source flags, ranks, scores and metadata but no user ID. Machine-readable selection and artifact provenance are in `selection.json` and `versions.json`.

## Reproduction

```powershell
$env:PYTHONPATH=(Resolve-Path src).Path
python -m pulserank.evaluate_multisource --batch-size 32
python scripts/execute_multisource_notebook.py
python -m pulserank.multisource --allocation pop50_content30_neural20 --k 100 --history N1 N2
python -m pytest -q
```

`notebooks/06_multisource_retrieval.ipynb` reads the saved validation results. This phase stops before ranking, frontend or final-test evaluation.

## Limitations

The same temporal-validation period was previously used to select the Phase 2 popularity/content configurations and the Phase 3 checkpoint, and now selects a retrieval allocation. The reported 70/20/10 advantage may therefore be optimistic; the original MIND dev final test is reserved for a later authorized stage. The fixed observation-based article pool cannot include articles whose prevalidation availability is unestablished, so all-positive recall includes misses that no source can recover under this protocol. Broad catalogue coverage does not establish reader satisfaction or ranking quality. The latency figures are warm component-sum measurements from shared source work, not an isolated production service benchmark. No final-test labels, ranker or frontend were used.
