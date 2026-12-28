# GoodNews Phase 2B: Content-Based Retrieval Report

**Status:** Complete  
**Evaluation split:** Phase 1C temporal validation  
**Reserved final test:** Original MIND dev, not evaluated  
**Selected content model:** 0.75 text cosine similarity + 0.25 category affinity

## 1. Executive summary

Phase 2B adds three full-catalogue content retrieval strategies: TF-IDF text cosine similarity, category affinity, and a weighted combination. Article features were fitted only on the fixed catalogue of **47,367** articles observed before the validation cutoff in temporal training data. A separate profile is constructed from each impression's original prior-click history. Empty or unusable profiles use Phase 2A's selected Bayesian-smoothed CTR fallback.

The validation-selected blend is **75% text / 25% category**. At K=100, it achieves **3.196% eligible micro recall**, **1.998% all-positive micro recall**, and **90.533% catalogue coverage**. The selected Phase 2A smoothed-CTR baseline achieves **5.419%**, **3.388%**, and **0.215%**, respectively. Content retrieval spreads recommendations across much more of the catalogue, but finds fewer logged positives. At K=500, the blend reaches **8.592% eligible micro recall** and **5.372% all-positive micro recall**, still below smoothed CTR's **14.222%** and **8.893%**.

The complete test suite passed: **22 tests**. The notebook executed all **3 code cells** using the in-process runner. No neural model, frontend, or final-test evaluation was performed.

## 2. Data boundaries and leakage controls

| Partition | Impressions | Role | Timestamp coverage |
| --- | ---: | --- | --- |
| Temporal train | 125,572 | Fit article preprocessing and popularity fallback | 2019-11-09 00:00:19 to 2019-11-13 20:36:19 |
| Temporal validation | 31,393 | Tune blend weight and evaluate retrieval | 2019-11-13 20:36:26 to 2019-11-14 23:59:13 |
| Original MIND dev | 73,152 | Reserved final test | 2019-11-15 00:00:01 to 2019-11-15 23:58:03 |

The eligible catalogue is **fixed for all validation impressions**. An article enters it only if its ID appeared in a temporal-training history or exposed candidate list before the first validation timestamp. This first observation is not an article publication time or proof that an article was available earlier. The catalogue does not incorporate validation observations. Each impression's *returned list* can still differ because articles in its own pre-impression clicked history are excluded.

The TF-IDF vocabulary, IDF values, category encoder, article matrices, and Phase 2A fallback statistics use training-known data only. Validation click labels are used for weight tuning and metrics, never to form a user profile or ranking input. The original MIND dev outcomes are not read by Phase 2B evaluation.

## 3. Article features and user profiles

### Article representation

Each document concatenates the article title and available abstract. The fitted TF-IDF vectorizer uses unigrams and bigrams, English stop words, `min_df=2`, Unicode accent stripping, a **30,000-term** maximum vocabulary, and sparse `float32` vectors. Missing abstracts leave the title usable. Of the 47,367 eligible articles, **2,448** have empty abstracts.

Category and subcategory are separately one-hot encoded, producing **278 dimensions**. Missing fields map to `[missing]`; unseen categories are ignored by the encoder. The fixed article index, sparse text and category matrices, fitted vectorizer, and encoder are cached in `artifacts/content/`.

### Impression-local profile and scores

For each impression, the model reads only that impression's ordered historical clicked IDs. Historical IDs without a fitted article vector are skipped. It mean-pools available historical TF-IDF vectors, then L2-normalizes the text profile; cosine similarity is the dot product with each article's normalized TF-IDF vector. Category affinity is the dot product of mean-pooled historical category/subcategory one-hot vectors with the candidate's encodings, divided by two. The weighted score is:

```text
score(article, impression) = w × text_cosine + (1 − w) × category_affinity
```

The three strategies use `text_cosine`, `category_affinity`, or their blend. Empty or unusable profiles receive the selected Phase 2A smoothed-CTR list. All strategies remove previously clicked articles. Equal scores are resolved by ascending article ID. The inference API returns article IDs, titles, combined scores, text similarity, category affinity, and a fallback flag.

## 4. Evaluation definitions

Phase 2B reuses Phase 2A's **full-catalogue retrieval** rules; it does not rank only the logged candidate list. Validation contains **48,488** clicked candidate occurrences. **30,539** are in the fixed eligible catalogue before history exclusion (62.98%). After excluding each impression's prior clicked IDs, **30,319** eligible positive occurrences remain (**62.529%** of all positives). **10,185** impressions have no eligible positive after exclusion.

- **Eligible Recall@K:** Hits among eligible, history-unseen clicked candidates divided by those eligible positives. Eligible macro recall averages per-impression fractions only where at least one eligible positive exists; eligible micro recall pools all hits and eligible positives.
- **All-positive Recall@K:** The same hits divided by *all* clicked candidates. Unavailable and history-excluded positives count as misses. All-positive macro recall averages over impressions with at least one click; all-positive micro recall pools all clicks. Every validation impression has a click.
- **Catalogue coverage:** Distinct eligible IDs returned across validation impressions divided by 47,367.
- **Latency:** Warm top-500 article-ID generation, excluding artifact loading, title lookup, and service overhead. Content scoring is shared across five tested configurations in batches; reported compute time is apportioned per model and impression.

Unexposed articles are not treated as negative feedback. These metrics can only detect logged clicked positives, not all articles a user might have found useful.

## 5. Weight tuning

Weights were chosen by the highest validation **micro all-positive Recall@100**. A lower weight would break an exact tie.

| Text weight | Category weight | Eligible micro Recall@100 | All-positive micro Recall@100 |
| ---: | ---: | ---: | ---: |
| 0.25 | 0.75 | 2.876% | 1.798% |
| 0.50 | 0.50 | 3.104% | 1.941% |
| **0.75** | **0.25** | **3.196%** | **1.998%** |

The same validation split was used to choose the weight and report the selected model's score. That estimate may be optimistic; no final-test result is claimed.

## 6. Retrieval results

### Micro Recall@K over eligible positives

| K | Text cosine | Category affinity | Weighted 0.75/0.25 | Phase 2A smoothed CTR |
| ---: | ---: | ---: | ---: | ---: |
| 10 | 0.465% | 0.139% | **0.534%** | 0.020% |
| 50 | 1.976% | 0.620% | **2.042%** | 3.173% |
| 100 | 3.051% | 1.263% | **3.196%** | 5.419% |
| 200 | 4.743% | 2.810% | **5.122%** | 8.302% |
| 500 | 8.021% | 4.928% | **8.592%** | 14.222% |

### Micro Recall@K over all positives

| K | Text cosine | Category affinity | Weighted 0.75/0.25 | Phase 2A smoothed CTR |
| ---: | ---: | ---: | ---: | ---: |
| 10 | 0.291% | 0.087% | **0.334%** | 0.012% |
| 50 | 1.235% | 0.388% | **1.277%** | 1.984% |
| 100 | 1.908% | 0.790% | **1.998%** | 3.388% |
| 200 | 2.966% | 1.757% | **3.203%** | 5.191% |
| 500 | 5.016% | 3.081% | **5.372%** | 8.893% |

At K=100, the selected blend has **3.276% eligible macro recall** and **2.001% all-positive macro recall**. At K=500, these rise to **8.541%** and **5.176%**. Full macro and micro values for every K, all tuned weights, and all three popularity models are in `all_content_metrics.csv` and `comparison_metrics.csv`.

![Eligible micro Recall@K](recall_eligible.png)

![All-positive micro Recall@K](recall_all.png)

## 7. Coverage and popularity bias

| Model | Distinct IDs @100 | Catalogue coverage @100 | Distinct IDs @500 | Catalogue coverage @500 |
| --- | ---: | ---: | ---: | ---: |
| Text cosine | 43,539 | 91.918% | 47,348 | 99.960% |
| Category affinity | 9,165 | 19.349% | 23,962 | 50.588% |
| Weighted 0.75/0.25 | 42,883 | 90.533% | 47,298 | 99.854% |
| Phase 2A smoothed CTR | 102 | 0.215% | 505 | 1.066% |

The exposure **tail** is the bottom 80% of eligible article IDs by temporal-training exposure count, with article ID breaking ties. At K=100, the weighted model returns **34,556 distinct tail IDs** across validation impressions, and **82.277%** of its recommendation slots contain tail IDs. Smoothed CTR returns **zero distinct tail IDs** at K=100. At K=500, the weighted model returns **37,845 distinct tail IDs**; smoothed CTR returns **five**. These figures show catalogue diversity, not relevance or fairness.

The top 1% of eligible articles by training exposure occupy **2.497%** of weighted-model slots at K=100, versus **30.958%** for smoothed CTR. Content-based personalization reduces this measured exposure concentration, while losing recall of logged clicks.

![Eligible catalogue coverage](catalogue_coverage.png)

## 8. History length, fallback, and missing abstracts

| History length | Impressions | Eligible positives | Eligible micro Recall@100 | Eligible micro Recall@500 | Fallback impressions |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0 | 801 | 791 | 6.700% | 16.941% | 801 |
| 1–5 | 4,599 | 3,567 | 2.607% | 6.224% | 0 |
| 6–20 | 10,788 | 9,185 | 3.615% | 9.592% | 0 |
| 21+ | 15,205 | 16,776 | 2.927% | 8.155% | 0 |

All **801** empty-history impressions use the popularity fallback. No additional validation impression required fallback because of missing fitted history metadata. The groups differ in the articles and users represented, so the recall differences do not establish that longer histories cause lower or higher performance.

Among eligible positive *occurrences*, **1,118** involve an article with an empty abstract; the selected model retrieves **58** of them by K=100 (**5.188%**). This is a conditional subset, not an overall missing-abstract success rate. Their titles remain available to the text encoder.

## 9. Personalized example and failure analysis

The saved example has a 79-article prior-click history, including 32 `news`, 11 `finance`, and 11 `sports` articles. Its top five selected-model recommendations are all similarly titled “Today in History” articles. Two eligible clicked articles in that impression, about a VW Beetle minibike and an elderly couple, are absent from the top 100. The example shows how shared headline terms and category affinity can cluster near-duplicate topics while missing unrelated interests. It does not represent overall performance. Article IDs, component scores, and the example's full titles are in `analysis.json`; no historical user ID is stored there.

## 10. Runtime and artifacts

Sparse matrices are cached; profiles and article similarities are processed in **32-impression batches**, without materializing the full impression-by-article score matrix. The selected weighted model's reported warm top-500 latency is **1.407 ms p50** and **2.610 ms p95 per impression**. Because shared scoring time was apportioned across five models, these values are not directly comparable to Phase 2A's standalone timing and do not predict service latency.

| Location | Contents |
| --- | --- |
| `src/pulserank/content.py` | Fitting, saved features, content strategies, fallback, batch retrieval, inference CLI |
| `src/pulserank/content_baseline.py` | Weight tuning, validation comparison, history and failure analysis, charts |
| `src/pulserank/retrieval_eval.py` | Shared Phase 2A/2B metric definitions and accumulators |
| `artifacts/content/` | Fitted TF-IDF and category encoders, sparse matrices, article index, metadata |
| `reports/content/` | CSV metrics, selected weight, analysis JSON, charts, this report |
| `notebooks/03_content_based.ipynb` | Executed analysis notebook |
| `tests/test_content.py` | Feature fitting, leakage boundary, missing fields, fallback and tie tests |

To reproduce from the repository root with Python 3.11 and project dependencies installed:

```bash
python -m pulserank.content_baseline
python scripts/execute_content_notebook.py
python -m pytest -q
python -m pulserank.content --strategy weighted --k 10 --history N1 N2
```

In PowerShell without an editable install, set `$env:PYTHONPATH=(Resolve-Path src).Path` before the module commands. The inference command returns article IDs, titles, combined scores, text similarities, category affinities, and fallback flags.

## 11. Limitations and next decision

- The fixed eligibility pool uses first observation as a conservative proxy; it does not establish publication or true availability time.
- Logged clicks provide incomplete relevance labels. Full-catalogue recall cannot assess unexposed useful articles and must not treat them as negatives.
- Weight tuning and reported validation metrics use the same split, so the selected score may be optimistic. The final test remains reserved.
- The category model has many equal scores; deterministic article-ID tie-breaking can affect its top-K output. Text similarity can overconcentrate on repeated headline patterns.
- The weighted model offers broad discovery but underperforms smoothed CTR on logged-click recall. It should remain a comparison candidate; this report does not recommend replacing the popularity baseline for recall-oriented retrieval.

**Phase 2B conclusion:** The sparse content pipeline works and substantially broadens catalogue reach. The selected blend does not surpass the Phase 2A smoothed-CTR baseline on validation recall. The next model stage can use this result as a measured retrieval benchmark while preserving the existing temporal and test-set boundaries.
