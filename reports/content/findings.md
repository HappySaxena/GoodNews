# Phase 2B content retrieval findings

The fixed validation catalogue contains 47,367 train-known articles. TF-IDF (30,000 terms) and one-hot category/subcategory encodings (278 dimensions) were fitted only on their train metadata. Impression profiles mean-pool vectors from the impression's original prior click history; IDs lacking fitted metadata are skipped. Empty or unusable profiles use the Phase 2A selected smoothed-CTR fallback. The original MIND dev final test was not evaluated.

## Validation comparison

All models use the same 31,393 validation impressions, 48,488 clicked candidates, 30,319 eligible positives after history exclusion, and 10,185 impressions without eligible positives. Metrics and denominators match Phase 2A full-catalogue retrieval. Validation selected text weight **0.75** and category weight **0.25** by highest micro all-positive Recall@100 among 0.25, 0.5 and 0.75 text weights.

| Model | Eligible micro R@100 | Eligible macro R@100 | All-positive micro R@100 | All-positive micro R@500 | Catalogue coverage @100 | Catalogue coverage @500 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Text cosine | 3.051% | 3.151% | 1.908% | 5.016% | 91.918% | 99.960% |
| Category affinity | 1.263% | 1.213% | 0.790% | 3.081% | 19.349% | 50.588% |
| Weighted 0.75/0.25 | **3.196%** | **3.276%** | **1.998%** | **5.373%** | 90.534% | 99.854% |
| Phase 2A smoothed CTR | 5.419% | 5.703% | 3.388% | 8.893% | 0.215% | 1.066% |

The selected content model improves catalogue reach substantially but retrieves fewer logged positives than the popularity baseline. At K=500 it reaches 8.592% eligible micro recall, versus 14.222% for smoothed CTR. The comparison covers all three popularity strategies in `comparison_metrics.csv`; curves are in `recall_eligible.png`, `recall_all.png` and `catalogue_coverage.png`. Validation was used for both tuning and reporting, so selected-model metrics may be optimistic.

## History, fallback and metadata

- **801** validation impressions have empty histories and use smoothed-CTR fallback. No additional impression required fallback because of missing fitted metadata. In the empty-history group, eligible micro Recall@100 is **6.700%**; for lengths 1–5 it is **2.607%**, 6–20 **3.615%**, and 21+ **2.927%**. These groups have different articles and denominators, so the differences do not establish a causal effect of history length.
- Among eligible positives, **1,118 clicked occurrences** involve articles with missing abstracts; **58** are retrieved at K=100 (5.188% eligible micro recall for this subset). Their titles remain available for text encoding. Missing abstracts are not treated as absent articles.
- A saved example with a 79-item history has many prior `news`, `finance` and `sports` clicks. The model's top five are all similarly titled “Today in History” articles. In the corresponding failure example, two eligible clicked articles on unrelated topics were absent from the top 100. This illustrates narrow lexical clustering and repetitive headline recommendations; `analysis.json` contains the full article examples without user IDs.

## Efficiency and limits

Sparse TF-IDF and category matrices are saved in `artifacts/content/`. Retrieval computes similarity in batches of 32 profiles and never stores the full impression-by-article matrix. The selected weighted model's reported warm p50/p95 latency is about **1.41/2.61 ms per impression**, with shared batch scoring time apportioned across five tested configurations. This timing excludes loading and title lookup and is not directly comparable to Phase 2A's standalone timing.

Article eligibility is based on first observation, not publication time. Logged clicks are incomplete relevance labels. The category model has many tied scores, resolved deterministically by article ID. No test-set outcomes, neural models or frontend were used.
