# Phase 5B: Logistic Regression Pointwise Ranking

## Scope and data

The ranker trains on all **4,579,191 logged temporal-train candidates** from Phase 5A and evaluates all **1,264,253 logged temporal-validation candidates** in their **31,393** original impression groups. Click labels are binary targets. No candidate is taken from a retrieval-model top-K list, and no unexposed article is assigned a negative label. Raw user IDs are absent; article IDs, impression keys, positions, timestamps and labels are retained only for audit and grouping and never enter the model matrix. Original MIND dev remains the reserved final test and was not evaluated.

The feature matrix uses the 20 ordered Phase 5A model features: 18 numerical/boolean features and category and subcategory strings. A `StandardScaler` is fitted incrementally on temporal train only; null article age is replaced with zero while its missing indicator remains a separate feature. A one-hot category encoder learns its vocabulary from train only and ignores unseen validation or serving categories. The model consumes the resulting sparse matrix. No validation click label affects preprocessing or input features. Phase 5A's time-safe article feedback counts remain fixed during validation.

`SGDClassifier(loss="log_loss", penalty="l2")` optimizes **unweighted binary cross-entropy** with L2 regularization in 50,000-row batches. It uses a deterministic seed, shuffled rows within each batch, constant learning rate 0.01 and averaged weights. Two complete train epochs are used. Three L2 strengths (alpha 0.000001, 0.00001 and 0.0001) are compared using validation log loss; the lowest-loss strength is saved. No classification-accuracy criterion or validation fit is used.

## Metric definitions

Pointwise validation reports log loss, ROC-AUC, average precision (PR-AUC), Brier score and reliability bins. The historical smoothed-CTR baseline is also a probability-like score and receives these pointwise metrics. TF-IDF similarity, category affinity and weighted content similarity are **ranking scores**, not calibrated click probabilities; they are evaluated as ranking baselines without treating them as CTR probabilities.

For each original logged impression, candidates sort by score descending and article ID ascending to break ties deterministically. MRR is reciprocal rank of the first clicked article, or zero without a click. NDCG@K uses binary gains discounted by `1/log2(rank+1)` and divides by the ideal DCG for `min(K, clicked_count)` positives; it is zero without positives. Precision@K divides clicks in the top `min(K, group_size)` by `min(K, group_size)`, so short lists are not penalized for missing slots. Group AUC is the tie-aware fraction of positive-negative pairs ordered correctly, with half credit for a tied score; it is undefined for all-positive or all-negative groups and omitted only from the group-AUC average. All other ranking metrics are macro means over all impressions. These logged-candidate metrics are separate from full-catalogue retrieval recall.

The baselines rank identical validation candidate groups using frozen Phase 5A fields: prior smoothed CTR; TF-IDF history/candidate cosine; mean category and subcategory affinity; and `0.75 * text_cosine + 0.25 * category_score`, matching the selected Phase 2B blend. No source score is fitted from validation labels.

## Measured results and interpretation

The two streamed training epochs each saw **4,579,191 rows**, **187,856 clicks** and 92 batches. Train-only preprocessing took **4.46 s**; the two epoch loops took **13.11 s** and **13.44 s** on this machine. The validation log-loss tuning results were **0.162924** (alpha `1e-6`), **0.164098** (`1e-5`), and **0.196861** (`1e-4`). The selected alpha is **`1e-6`**. These are validation selection results, so they are not an unbiased final-test estimate.

### Pointwise validation

| Model | Log loss | ROC-AUC | PR-AUC (average precision) | Brier score |
| --- | ---: | ---: | ---: | ---: |
| Logistic | 0.162924 | 0.596572 | 0.064497 | 0.037097 |
| Historical smoothed CTR | **0.161300** | 0.589901 | 0.049601 | **0.036878** |

There are **1,264,253** validation exposures and **48,488** clicks (3.835% observed CTR). Logistic improves discrimination by ROC-AUC and PR-AUC, but the historical-CTR baseline has lower log loss and Brier score. Logistic is **overconfident** in the validation reliability bins: among 67,391 predictions between 0.1 and 0.2, the mean prediction is 0.1309 while observed CTR is 0.0752. Calibration was assessed, not corrected; these scores should not be presented as well-calibrated CTR probabilities.

### Logged-impression ranking validation

| Model | MRR | NDCG@5 | NDCG@10 | Precision@5 | Precision@10 | Group AUC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Logistic | 0.296517 | 0.270948 | 0.331407 | 0.116718 | 0.105780 | 0.581404 |
| Historical smoothed CTR | 0.270218 | 0.243391 | 0.305381 | 0.104410 | 0.099950 | 0.568664 |
| TF-IDF text cosine | 0.328547 | 0.299481 | 0.356185 | 0.122057 | 0.107289 | 0.594148 |
| Category affinity | 0.306659 | 0.281985 | 0.341128 | 0.118285 | 0.106095 | 0.590736 |
| Weighted content | **0.335943** | **0.308545** | **0.365705** | **0.126230** | **0.109586** | **0.611705** |

Every model was evaluated on the **same 31,393 logged candidate groups**. Every group had both labels, so group AUC was defined in all 31,393 groups. Logistic beats historical CTR on all listed ranking metrics. Weighted content is stronger than logistic; its NDCG@10 is **0.034298 higher**. The category baseline uses the mean of Phase 5A category and subcategory history affinities, and weighted content uses the Phase 2B 0.75 text / 0.25 category formula on those saved features. This is a logged-candidate scoring comparison; it does not replace the Phase 2 full-catalogue retrieval evaluation.

### Segments, coefficients, and failures

| History length | Groups | Logistic NDCG@10 | Historical CTR NDCG@10 |
| --- | ---: | ---: | ---: |
| 0 | 801 | 0.287658 | **0.316507** |
| 1–5 | 4,599 | **0.345094** | 0.332879 |
| 6–20 | 10,788 | **0.344734** | 0.321384 |
| 21+ | 15,205 | **0.320115** | 0.285124 |

The empty-history segment favors historical CTR, so popularity remains a useful fallback. Examples in `examples.json` show a 20-candidate impression where logistic places a clicked sports article in its top 10 and historical CTR does not, a 106-candidate impression where historical CTR finds a click in the top 10 and logistic does not, and a 21-candidate impression where both miss both clicks in the top 10. These are illustrative examples, not aggregate estimates; they omit user and impression IDs.

Among standardized numeric inputs, larger positive coefficients include `log1p_prior_clicks` (**+1.1583**), smoothed historical CTR (**+0.2811**), TF-IDF cosine (**+0.2433**), and category affinity (**+0.1992**). Negative numeric associations include `log1p_prior_exposures` (**−0.8223**), prior clicks (**−0.1971**) and history-contains-candidate (**−0.1568**). Prior clicks and its log, plus exposure counts and CTR, are correlated, so individual signs are conditional associations and should not be read as causal effects. Numeric coefficients refer to **one training standard deviation**; `coefficients.csv` also reports the implied raw-unit coefficient. One-hot category coefficients are relative to a collinear full one-hot basis and intercept, so their absolute negative values are not meaningful category effects. Missing article metadata was constant zero and has coefficient zero.

The artifact contains **243 transformed features** and a **13,027-byte** joblib payload. Reloaded inference matched the first 25 saved validation predictions exactly and repeated predictions were identical. The complete suite passed **50 tests**. Three notebook code cells executed successfully. Machine-readable results and charts are in this directory; no user IDs appear in the examples.

## Artifacts and reproduction

`artifacts/ranking/logistic/{ranker.joblib,metadata.json}` contains the selected classifier and train-fitted scaler and encoder. The metadata pins Phase 5A feature order and schema fingerprint. `LogisticRanker.load` validates both and `predict_proba` accepts arbitrary candidate feature rows from the Phase 5A serving builder.

```powershell
$env:PYTHONPATH=(Resolve-Path src).Path
python -m pulserank.train_logistic_ranker --epochs 2 --batch-size 50000
python scripts/execute_logistic_notebook.py
python -m pytest -q
```

On this machine, a Python environment with the dependencies installed must be active for these commands. The notebook is `notebooks/08_logistic_ranker.ipynb`. Phase 5B stops before LightGBM, LambdaMART or final-test evaluation.
