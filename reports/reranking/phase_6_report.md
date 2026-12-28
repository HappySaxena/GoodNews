# Phase 5E and Phase 6: ranker selection and diversity-aware re-ranking

## Primary ranker

All completed models were compared on the same 31,393 logged temporal-validation impressions using the existing article-ID tie break. [The selection table](ranker_selection.json) retains every competing model and its metrics. LambdaMART has the highest NDCG@10 (**0.392117**), narrowly ahead of pointwise LightGBM (**0.391491**, +0.000626 or +0.16% relative). It also has higher MRR (**0.358563** versus **0.355461**). Pointwise LightGBM has higher group AUC and Precision@10. LambdaMART's saved model has 97 trees and occupies **401,819 bytes** versus 184 trees and **764,558 bytes** for pointwise LightGBM; its previously measured median scoring latency at 500 candidates was **4.189 ms** versus **5.277 ms**. LambdaMART is the primary ranker. All other artifacts remain available. Its outputs are ranking scores, not calibrated probabilities.

## Re-ranking methods

The relevance-only baseline sorts LambdaMART scores descending with article-ID ties. MMR greedily maximizes `lambda * normalized_relevance - (1-lambda) * maximum_selected_TFIDF_cosine`, where min-max normalization occurs within each deduplicated candidate list. The tested lambda values are **1.0, 0.85, 0.70 and 0.50**. Category-aware alternatives cap each category at **2** or **3** articles, relaxing the cap when necessary to fill the feed. All methods accept 10 and 20 article feeds. Duplicate IDs keep their highest-scoring occurrence; identical scores break by ID. Missing article vectors contribute zero to the MMR penalty, and missing-vector pairs are excluded from measured intra-list diversity (ILD). TF-IDF and category transforms remain frozen from temporal train. The re-ranker changes ordering only; original input tables and retrieval models were not modified.

ILD is `1 - mean pairwise TF-IDF cosine` among pairs with available vectors. Unique category count and maximum category share measure category spread and concentration. Long-tail exposure is the share of feed articles with **at most 10 frozen temporal-train prior exposures**. Logged results average each relevance or category metric over all **31,393 original impressions**; ILD pools valid pairs. For MRR, candidates after the feed prefix retain relevance order, preserving the original group denominator. The first ten positions are identical whether requesting 10 or 20 articles, and diversity is reported at both sizes.

## Full logged-validation trade-off

| Strategy | NDCG@5 | NDCG@10 | MRR | Precision@10 | ILD@10 | Unique categories@10 | Max category share@10 | Long-tail share@10 | Mean re-rank ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Relevance | .333136 | .392117 | .358563 | .115320 | .990996 | 5.025 | .424 | .691 | .150 |
| MMR 1.00 | .333136 | .392117 | .358563 | .115320 | .990996 | 5.025 | .424 | .691 | .126 |
| **MMR 0.85** | .332911 | .392056 | .358480 | .115320 | .992385 | 5.061 | .420 | .690 | .361 |
| MMR 0.70 | .332258 | .391356 | .358008 | .115103 | .993673 | 5.101 | .416 | .689 | .348 |
| MMR 0.50 | .330339 | .389213 | .356915 | .114520 | .995402 | 5.175 | .408 | .688 | .343 |
| Category cap 2 | .326410 | .379524 | .353709 | .110252 | .994519 | 6.262 | .253 | .684 | .275 |
| Category cap 3 | .331120 | .386614 | .356696 | .112880 | .993480 | 5.647 | .317 | .683 | .287 |

Against relevance-only, MMR 0.85 changes NDCG@10 by **−0.000061 (−0.016% relative)** while increasing ILD@10 by **+0.001389 (+0.140% relative)**. MMR 0.70 costs **−0.000761 (−0.194%)** NDCG; MMR 0.50 costs **−0.002904 (−0.741%)**. Category caps cost **−0.012593 (−3.211%)** and **−0.005503 (−1.403%)** for limits 2 and 3, respectively. [Full metrics](logged_validation_metrics.csv) include diversity@20, absolute and relative NDCG changes, and valid-pair counts; the [trade-off plot](relevance_diversity.png) shows the options.

The selected feed policy is **MMR 0.85**: among strategies with a positive ILD gain and at most **0.1% relative NDCG@10 loss**, it has the highest ILD@10. This favors a small relevance cost. The threshold and fallback to relevance-only are saved in [selection.json](selection.json). Selection and measurement share validation data, so the reported trade-off may be optimistic.

## Actual multi-source candidates, without click labels

A separate [64-impression audit](retrieved_sample_metadata.json) used evenly spaced original temporal-validation histories and timestamps. Each list came from the existing selected **70/20/10 popularity/content/neural retriever at K=500**, was scored with frozen Phase 5A serving features and LambdaMART, then re-ranked. The audit read **no click labels** and computed no relevance metric. All lists contained 500 unique candidates and excluded history articles.

| Feed | Strategy | ILD | Mean unique categories | Mean max category share | Long-tail share | Mean re-rank ms |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 10 | Relevance | .928272 | 2.391 | .764 | .330 | 6.416 |
| 10 | MMR 0.85 | .958867 | 2.703 | .728 | .281 | 9.208 |
| 20 | Relevance | .921547 | 3.313 | .736 | .402 | 6.416 |
| 20 | MMR 0.85 | .955321 | 3.672 | .711 | .336 | 9.208 |

The selected MMR setting improved text and category spread in this sample, while **reducing long-tail exposure**. This is a descriptive diversity check, not evidence of click improvement on retrieved feeds. Mean latency measures the re-ranking call on 500 candidates, including its score normalization and greedy selection; it excludes retrieval, ranker scoring and TF-IDF similarity construction. [Per-impression data](retrieved_diversity_sample.csv), [summary](retrieved_diversity_summary.csv), [category chart](retrieved_diversity.png), and [example feeds](retrieved_example_feeds.json) are saved separately.

## Engineering and scope

`FeedReranker` and `FinalFeedService` compose the existing retrieval, Phase 5A serving features and primary ranker without a backend or frontend. The vectorized MMR update matched a direct greedy implementation in tests. The [executed notebook](../../notebooks/11_reranking.ipynb) presents selection, logged results and the label-free retrieved audit. The complete test suite passed **65 tests** in the final environment: seven Phase 6 tests were added to Phase 5D's 53 passes, and installing the optional FAISS dependency enabled five tests that were previously skipped. The frozen content artifact was fitted with scikit-learn 1.7.2; the environment was aligned to that version. Original MIND dev remains reserved, and no model was retrained.
