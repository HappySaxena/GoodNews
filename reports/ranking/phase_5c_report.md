# Phase 5C: LightGBM pointwise ranking

## Data and training

The model uses the Phase 5A logged candidate rows and the same 20 ranking inputs as Phase 5B. It preserves 4,579,191 temporal training candidates (187,856 clicks) and 1,264,253 validation candidates (48,488 clicks) in 31,393 original impression groups. Numeric missing values remain missing; category and subcategory codes use train-only vocabularies, with unseen values marked missing. Labels, article IDs, positions, timestamps and impression keys do not enter the model. The original MIND dev final test was not evaluated.

LightGBM 4.7.0 used the binary cross-entropy objective, CPU with four threads, 127 bins, deterministic column-wise histograms and patience 25 on validation log loss. The search was limited to 31 versus 15 leaves, both at learning rate 0.05 and at most 300 estimators. The 31-leaf run stopped at iteration **184** after **82.1 seconds**; the 15-leaf run stopped at iteration **201** after **71.9 seconds**. Selection used validation NDCG@10: **0.391491** versus **0.389994**. Full configurations and timings are in [tuning](lightgbm_tuning.csv). This validation-based selection may make the reported validation performance optimistic.

## Validation measurements

| Scorer | MRR | NDCG@5 | NDCG@10 | Group AUC | Precision@5 | Precision@10 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| LightGBM | .355461 | .329030 | **.391491** | .659737 | .134257 | .116234 |
| Smoothed CTR | .270218 | .243391 | .305381 | .568664 | .104410 | .099950 |
| Text similarity | .328547 | .299481 | .356185 | .594148 | .122057 | .107289 |
| Category affinity | .306659 | .281985 | .341128 | .590736 | .118285 | .106095 |
| Weighted content | .335943 | .308545 | .365705 | .611705 | .126230 | .109586 |
| Logistic regression | .296517 | .270948 | .331407 | .581404 | .116718 | .105780 |

LightGBM's NDCG@10 improvement was **+.086110 (+28.20%)** over smoothed CTR, **+.035306 (+9.91%)** over text, **+.050363 (+14.76%)** over category affinity, **+.025786 (+7.05%)** over weighted content and **+.060084 (+18.13%)** over logistic. [The machine-readable summary](lightgbm_summary.json) contains absolute and relative differences for every requested ranking metric.

Pointwise log loss was **0.154328**, ROC-AUC **0.683297**, PR-AUC **0.090294**, and Brier score **0.036099**. Calibration is imperfect: among 1,217,900 candidates below 0.1 predicted probability, mean prediction was .030515 and observed CTR .034712. The 0.1–0.2 bin predicted .128999 against .117573 observed. Higher bins are sparse; [calibration counts](lightgbm_calibration.csv) and [reliability chart](lightgbm_calibration.png) show the complete result.

## Interpretation and segments

[Gain importance](lightgbm_importance_gain.png) ranks smoothed historical CTR, text cosine and subcategory highest. [Split importance](lightgbm_importance_split.png) ranks subcategory first, followed by CTR and history length. The difference reflects how often categorical partitions are used versus their aggregate loss reduction. Neither measure establishes causation, and correlated features share predictive information.

The [CTR by text](lightgbm_interaction_ctr_text.csv) and [history by exposure](lightgbm_interaction_history_exposure.csv) tables summarize joint validation bins. For example, within historical CTR above .1 and text cosine above .3, mean prediction was .379944 and observed CTR .542424 across 330 rows. These joint patterns show nonlinear association and local calibration gaps; they do not isolate causal interactions. [Charts](lightgbm_interaction_ctr_text.png) visualize the bins.

NDCG@10 by original history length was **.314493** for empty history (801 groups), **.369016** for 1–5 (4,599), **.400146** for 6–20 (10,788), and **.396205** for 21+ (15,205). For 375,506 candidate rows missing a prior first observation, mean prediction was .037980 versus observed CTR .047800; the 888,747 previously observed rows had .033234 versus .034362. [Cold-start table](lightgbm_cold_start.csv) and failure examples in the [summary](lightgbm_summary.json) give the counts and original clicked/top-ten article IDs. Failure cases are illustrative, not a random sample.

## Engineering and limits

`LightGBMRanker.load()` checks the Phase 5A schema hash and scores arbitrary feature rows, including newly retrieved candidates after Phase 5A serving feature construction. Saved and loaded predictions matched exactly on 500 validation rows. Warm 30-run median scoring latency, including preprocessing, was **2.758 ms** for 100 candidates and **5.277 ms** for 500; p95 was **3.208/5.693 ms** on this CPU. The model and train-only vocabulary are in `artifacts/ranking/lightgbm/`; [importance CSV](lightgbm_feature_importance.csv), charts, [executed notebook](../../notebooks/09_lightgbm_ranker.ipynb) and all metrics are in `reports/ranking/`. The complete test suite passed **47 tests with 1 skipped**. Results concern logged candidate ordering, not full-catalogue retrieval quality.
