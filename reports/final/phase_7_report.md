# Phase 7: final held-out evaluation and ablations

## Frozen scope and test preparation

[The configuration manifest](frozen_configuration.json) was written before accessing original MIND dev click labels. It fixes smoothed CTR (alpha 100), weighted content (0.75 text / 0.25 category), the epoch-5 two-tower checkpoint, FlatIP, 70/20/10 multi-source allocation at 500 candidates, LambdaMART, MMR lambda 0.85 and feeds of 10 and 20. It also records artifact hashes, metric definitions, the six ablations, quota redistribution and the deterministic sample. No model was refitted or switched after seeing test results.

The test-eligible catalogue contains **51,282 articles**. The frozen text vectorizer, category encoder and SVD transformed **3,915** articles newly eligible since validation; the frozen item tower generated their embeddings. Recomputed embeddings for the original 47,367 articles matched the saved ones within **2.09e−7** maximum absolute difference. The separate 51,282-vector FlatIP index contains no unsupported eligible IDs. [Catalogue metadata](../../artifacts/final/test_catalogue/metadata.json) records sizes and checks. All **73,152** original test impression groups and **2,740,998** logged candidates received ranking features; no candidate lacked metadata, and training feedback counts remained frozen. Test labels were attached only after feature construction. [Preparation audit](test_ranking_preparation.json).

Across all test impressions there were **111,383 distinct per-impression clicked IDs**, of which **85,354 (76.631%)** were eligible after original-history exclusion; **188** eligible clicked IDs were excluded as previous history and **14,012** impressions had no eligible clicked article. This is observation-based availability, not publication time. [Full eligibility audit](test_eligibility_full.json). The expensive retrieval, feed and ablation runs use **2,048 evenly spaced test impressions**, fixed in the manifest before labels. Their 3,181 observed clicked IDs include 2,442 eligible positives (76.768%). All logged ranking and re-ranking results below cover the full 73,152 impressions. The sample limits precision and should not be represented as a full-test retrieval result.

```mermaid
flowchart LR
    H[Original pre-impression history] --> P[Train-frozen smoothed CTR]
    H --> C[Train-fitted TF-IDF and categories]
    H --> U[Frozen user tower]
    U --> I[Test FlatIP: 51,282 frozen item embeddings]
    P --> M[70/20/10 merge, K=500]
    C --> M
    I --> M
    M --> F[Phase 5A serving features, frozen feedback]
    F --> L[Frozen LambdaMART]
    L --> R[MMR lambda 0.85]
    R --> O[Feeds of 10 and 20]
```

## Retrieval on the predeclared sample

The table gives **all-positive micro Recall@K** from the original clicked IDs. Each model used the same eligibility pool and impression denominators. The full system's K<500 rows are **prefixes of its frozen K=500 merged list**; the first 350 merged positions follow the popularity quota. Earlier Phase 4B validation at K=100/200 used separate quota allocations, so only full-system K=500 is directly paired in [validation versus test](retrieval_validation_vs_test.csv).

| Model | @10 | @50 | @100 | @200 | @500 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Smoothed CTR | 0 | 0 | .001257 | .002515 | .007545 |
| Weighted content | .003144 | .011003 | .021063 | .034580 | **.058787** |
| Two-tower FlatIP | .001257 | .007545 | .011003 | .016661 | .029865 |
| Frozen multi-source | 0 | 0 | .001257 | .002515 | .033323 |

At K=500, eligible micro recall was **.009828 / .076577 / .038903 / .043407** for popularity, content, neural and full multi-source respectively. Their corresponding eligible macro recall was **.006955 / .074572 / .038149 / .040416**, and all-positive macro recall **.005049 / .057645 / .029711 / .030974**. [The complete K table](retrieval_metrics_sample.csv) reports eligible and all-positive micro/macro recall at every requested K, plus eligibility coverage, catalogue coverage and long-tail measures.

At K=500, catalogue coverage was **.99% / 89.90% / 18.45% / 56.10%** in the same order. Long-tail catalogue coverage, using the bottom 80% of test-eligible IDs by frozen training exposure, was **.005% / 90.42% / 18.47% / 57.32%**. Content retrieval outperformed the frozen multi-source allocation in this held-out sample. The selected allocation was not changed. The sample's full-system all-positive micro Recall@500 (**.033323**) is below the validation full-system result (**.096890**); different eligibility and candidate distributions, the larger test catalogue, and sample uncertainty may all contribute. These data do not isolate a cause. [Recall chart](test_retrieval_recall.png).

## Logged-impression ranking on all test groups

These metrics use the original exposed test candidates, not generated retrieval candidates. All models share the same 73,152 groups, labels, article-ID tie break and metric implementation.

| Model | MRR | NDCG@5 | NDCG@10 | Group AUC | Precision@5 | Precision@10 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Smoothed CTR | .266977 | .240321 | .304145 | .523425 | .103483 | .102311 |
| Text similarity | .319197 | .293696 | .356249 | .575843 | .123532 | .112652 |
| Category affinity | .340686 | .322850 | .382230 | .613352 | .133710 | .116926 |
| Weighted content | .353413 | .333502 | .392720 | .622956 | .137090 | .118614 |
| Logistic | .274298 | .256909 | .323251 | .572351 | .113079 | .108612 |
| **Pointwise LightGBM** | **.369445** | **.350530** | **.411463** | **.654446** | .143761 | **.123172** |
| Frozen LambdaMART | .365896 | .349330 | .408699 | .644373 | **.144231** | .122711 |

Pointwise LightGBM surpassed the frozen LambdaMART choice by **0.002764 NDCG@10** on test, reversing their narrow validation order. This is a held-out finding, not a reason to retune the submitted configuration. [Full ranking metrics](logged_ranking_metrics.csv) and [validation-to-test changes](ranking_validation_vs_test.csv) give every model. Probability metrics were calculated only for probability scorers: smoothed CTR log loss **.169105**, logistic **.174183**, and pointwise LightGBM **.162066**; the latter had ROC-AUC **.681167**, PR-AUC **.092326**, and Brier **.038216**. In the pointwise model's 0–0.1 probability bin, mean prediction was **.030330** versus **.037914** observed click rate across 2,674,765 rows, showing underprediction in that broad bin. [Probability metrics](pointwise_probability_metrics.csv) and [calibration bins](pointwise_lightgbm_calibration.csv) are saved. Raw LambdaMART scores were never treated as probabilities.

## Re-ranking on all logged test groups

Relevance-only LambdaMART ordering reached **.408699 NDCG@10**, **.365896 MRR** and **.122711 Precision@10**. Frozen MMR 0.85 reached **.408075 NDCG@10**, **.365693 MRR** and **.122493 Precision@10**. Its NDCG@10 change was **−.000624 (−.153% relative)**, larger than the validation loss of −.016%. ILD@10 increased **.988891 → .990861**, unique categories@10 **4.800 → 4.851**, and maximum category share fell **.434 → .429**. Long-tail share moved **.909611 → .909063**. The frozen MMR policy was retained. [Full 10/20 feed diversity and relevance metrics](logged_reranking_metrics.csv), [validation comparison](reranking_validation_vs_test.csv), and [changed-group examples](logged_reranking_cases.json) are saved.

## Generated feeds and ablations on the fixed sample

The full pipeline first retrieved 500 eligible, history-excluded articles, constructed features without test labels, scored with LambdaMART, then applied MMR. Observed-click recall divides hits in generated feeds by **all 3,181 original clicked IDs**, or by **2,442 eligible clicked IDs** for the eligible variant. Other retrieved but unexposed articles were **unjudged**, never labeled as negative. [Feed metrics](ablation_feed_metrics.csv) provide micro/macro variants and coverage.

| Frozen configuration or ablation | All-positive Recall@10 | All-positive Recall@20 |
| --- | ---: | ---: |
| Full: 70/20/10, LambdaMART, MMR | .003772 | .007545 |
| Popularity-only retrieval | 0 | 0 |
| Without content: 90/0/10 | .004401 | .006287 |
| Without neural: 80/20/0 | .004087 | .007545 |
| Pointwise LightGBM instead of LambdaMART | **.008174** | **.016033** |
| Relevance-only instead of MMR | .004715 | .009117 |

The full system found **12 observed clicks at 10** and **24 at 20**. Pointwise LightGBM found **26 / 51** with the same retrieved candidates and frozen MMR. Relevance-only found **15 / 29**. These are sparse observed-click outcomes on a fixed sample, not complete relevance judgments or online CTR estimates. Removing a source reallocates its quota to popularity as frozen in the manifest; every ablation keeps K=500 and the same eligibility and denominators. [Ablation chart](ablation_recall.png) and [diversity table](ablation_diversity.csv) show that the full MMR feed has ILD@10 **.945792** versus **.914337** without MMR, alongside the recall cost.

## Measured performance

Observed warm CPU wall-clock latency on the 2,048-impression sample is below. Complete-pipeline percentiles were measured directly per impression, not assembled from stage percentiles. Re-ranking includes TF-IDF pairwise similarity; candidate retrieval excludes the separately timed user embedding. Empty or unusable histories use the frozen popularity fallback and have zero user-embedding time.

| Stage | p50 ms | p95 ms | p99 ms |
| --- | ---: | ---: | ---: |
| User embedding | 1.094 | 1.816 | 2.538 |
| Candidate retrieval | 46.050 | 61.814 | 70.979 |
| Feature construction | 9.448 | 12.418 | 14.613 |
| LambdaMART ranking | 12.594 | 16.683 | 20.317 |
| Similarity and MMR | 14.053 | 19.870 | 23.633 |
| **Complete pipeline** | **75.847** | **126.410** | **188.919** |

The complete-pipeline row comes from a direct `FinalFeedService` call on the same fixed test histories, with offline metric accumulation outside its timer. Stage rows come from the ablation evaluation pass, so their percentiles must not be summed or interpreted as a decomposition of the separately timed complete row. The machine has an Intel Family 6 Model 154 CPU, **8 physical / 12 logical cores**, **16.87 GB RAM**, four Torch CPU threads and no CUDA. Sampled process RSS rose from **785 MB** after artifact loading to a peak of **814 MB**. The test FlatIP file is **13.13 MB**, the LambdaMART model **0.402 MB**, the pointwise model **0.765 MB**, and the two-tower checkpoint **78.58 MB**. [Latency JSON](latency.json) records exact bytes, percentiles and hardware; [chart](latency_breakdown.png) visualizes the stages. These measurements exclude process startup and artifact loading.

## Failure analysis and limits

The full retriever found **106 of 3,181** sample observed clicks at K=500; the final feed retained **24 at K=20**. This separates candidate-generation misses from later ordering misses. [Pipeline examples](pipeline_failure_cases.json) include both cases, while [logged ranking cases](logged_failure_cases.json) show clicked articles below the top ten. The examples are illustrative, not a representative random sample. Popularity-only final feeds found no observed clicks in this sample despite nonzero K=500 retrieval recall. The stronger held-out content retriever and pointwise ranker ablation suggest that source quota and ranker generalization deserve investigation on a future development split; the held-out test must not be reused for selection.

The sample cannot establish population-level online performance. Availability is inferred from first observation and may omit genuinely available articles. Logged impressions provide judgments only for their original exposures; generated unexposed articles lack labels. Test catalogue expansion, frozen feedback counts, unknown first-observation features and temporal distribution shift may affect results. No validation/test click outcomes entered features or model fitting. Original MIND dev was used once for this final evaluation, so subsequent tuning requires new data.

For any later service, monitor candidate fill rate, unsupported metadata, history exclusion, source overlap, ranking feature missingness, category concentration, long-tail exposure, p50/p95/p99 latency and index/model version hashes. A proposed online A/B test would compare the frozen full policy with a predeclared baseline, randomize by stable anonymous session or user assignment, measure clicks and dwell time with guardrails for latency and category concentration, and stop on a fixed sample-size or time rule set before launch. No online experiment was run and no online CTR gain is claimed.

The [executed notebook](../../notebooks/12_final_evaluation.ipynb), [machine-readable summary](final_metrics.json), test preparation records, metrics, charts and frozen manifest reproduce this report. An independent [candidate-order validator](../../scripts/validate_final_ranking.py) checked all 73,152 saved groups against original IDs, positions and labels. The complete suite passed **68 tests** (three new Phase 7 checks added to the prior 65). No backend or frontend was implemented.
