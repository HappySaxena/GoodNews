# Phase 5D: LambdaMART learning to rank

## Data and grouping

This run reuses the Phase 5A leakage-safe feature tables and temporal partitions. The 4,579,191 training rows form **125,572** original contiguous impressions with **187,856** binary clicks; the 1,264,253 validation rows form **31,393** impressions with **48,488** clicks. Group-size arrays were checked against row totals, impression keys, original candidate positions and per-group positive counts before fitting. All groups had at least one clicked and one nonclicked candidate. The policy is to retain intact groups even if future data contains a group without informative pairs; such a group supplies no pairwise gradient. Grouping makes LambdaMART optimize within-impression clicked versus nonclicked order, rather than treating all candidate rows as independent examples. No retrieval model or reserved MIND dev test data was used.

Numeric missing values remain missing and category/subcategory codes use only temporal-train vocabulary. IDs, labels, timestamps and positions are excluded from model inputs. LightGBM 4.7.0 ran on CPU with four threads and 127 histogram bins. The objective is `lambdarank`, binary `label_gain=[0,1]`, `lambdarank_truncation_level=13`, and validation NDCG at **10 and 5**. Truncation 13 emphasizes the head of the ranking while allowing pairs around the top ten. Early stopping monitors validation NDCG@10 with patience 25; the search compared only 31 versus 15 leaves, both at learning rate .05 and at most 300 iterations. The selected 31-leaf model stopped at **iteration 97** after **56.1 seconds**, versus iteration 32 and 24.0 seconds for 15 leaves. [Tuning](lambdamart_tuning.csv) and [training curves](lambdamart_training_curve.png) contain measured results. Validation-based selection can make these validation estimates optimistic.

## Logged-impression ranking

| Scorer | MRR | NDCG@5 | NDCG@10 | Group AUC | Precision@5 | Precision@10 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| LambdaMART | **.358563** | **.333136** | **.392117** | .654968 | **.135302** | .115320 |
| Smoothed CTR | .270218 | .243391 | .305381 | .568664 | .104410 | .099950 |
| Text similarity | .328547 | .299481 | .356185 | .594148 | .122057 | .107289 |
| Category affinity | .306659 | .281985 | .341128 | .590736 | .118285 | .106095 |
| Weighted content | .335943 | .308545 | .365705 | .611705 | .126230 | .109586 |
| Logistic regression | .296517 | .270948 | .331407 | .581404 | .116718 | .105780 |
| Pointwise LightGBM | .355461 | .329030 | .391491 | **.659737** | .134257 | **.116234** |

LambdaMART's NDCG@10 absolute and relative improvement was **+.086736 (+28.40%)** over smoothed CTR, **+.035932 (+10.09%)** over text similarity, **+.050989 (+14.95%)** over category affinity, **+.026412 (+7.22%)** over weighted content, **+.060710 (+18.32%)** over logistic, and **+.000626 (+0.16%)** over pointwise LightGBM. [The summary](lambdamart_summary.json) records absolute and relative changes for every requested metric. The pointwise model retains higher group AUC and Precision@10. LambdaMART outputs uncalibrated ranking scores; log loss and Brier score were not computed from them.

LightGBM's built-in validation NDCG@5/@10 at the selected iteration was **.333090/.392026**. The existing evaluator, which breaks ties by article ID, reports **.333136/.392117**. Exactly **6,171 of 31,393** validation groups had score ties. Replaying NDCG with stable original row-order ties reproduced the built-in results to numerical precision; [the verification](lambdamart_ndcg_verification.json) records both conventions. All comparison rows above use the same existing evaluator and article-ID tie break as Phases 5B and 5C.

## Interpretation and segments

[Gain importance](lambdamart_importance_gain.png) puts historical smoothed CTR first, followed by subcategory, text cosine and subcategory affinity. [Split importance](lambdamart_importance_split.png) emphasizes subcategory because it is partitioned frequently. A [within-model gain-share comparison](lambdamart_vs_pointwise_importance.png) shows that both prioritize CTR, text and subcategory, but LambdaMART places prior exposures higher. Importance measures predictive use in these fitted trees and is not causal.

NDCG@10 by history length was **.299258** for empty history (801 impressions), **.368226** for 1–5 (4,599), **.403992** for 6–20 (10,788), and **.395810** for 21+ (15,205). The empty-history result is lower than pointwise LightGBM's .314493. Among 30,013 impressions containing at least one article without a prior first observation, LambdaMART reached **.384644 NDCG@10**, versus **.384156** for pointwise LightGBM. In 1,380 impressions where all candidates had prior observations, scores were **.554654** versus **.551019**. These cohorts differ in candidate mix and are descriptive, not controlled cold-start effects. [Cold-start metrics](lambdamart_cold_start_segments.csv) and [paired success and failure cases](lambdamart_paired_cases.json) provide the group counts and representative clicked/top-ten IDs. Cases include LambdaMART-only top-ten hits, pointwise-only hits and shared misses; they are examples rather than a random sample.

## Serving, checks and scope

`LambdaMARTRanker.load()` verifies the Phase 5A schema fingerprint and accepts arbitrary Phase 5A feature rows from retrieved candidates. Saved and reloaded scores matched exactly on 500 validation rows. Warm 30-run median scoring time, including preprocessing, was **2.8037 ms** for 100 candidates and **4.1894 ms** for 500; p95 was **3.3082/4.6198 ms** on this CPU. Model, vocabulary, configuration and schema are in `artifacts/ranking/lambdamart/`. The [executed notebook](../../notebooks/10_lambdamart_ranker.ipynb), [feature importance CSV](lambdamart_feature_importance.csv), ranking table and charts are in `reports/ranking/`.

The full suite passed **53 tests with 1 skipped**. Six new Phase 5D tests increased the current-environment count from Phase 5C's 47 passes; the skipped FAISS test requires the optional `faiss` package, which is absent here. The older Phase 5B count reflects its earlier run environment. These results measure ordering among logged candidates, not a re-ranking pipeline or full-catalogue retrieval.
