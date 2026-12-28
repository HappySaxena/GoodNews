# Phase 2A popularity retrieval findings

All fitted counts come from the Phase 1C temporal **train** partition (4,579,191 exposed candidates and 187,856 clicks; global CTR 4.1024%). Alpha and the strategy were chosen on temporal validation. Original MIND dev was not evaluated.

## Method and denominators

The conservative validation catalogue contains 47,367 article IDs observed before the first validation impression in train histories or exposures. Of these, 30,535 have no temporal-train exposures; click/exposure models assign them zero, while smoothed CTR assigns the global CTR prior. Titles come from train metadata. Every query excludes its own original pre-impression clicked history. Score ties use ascending article ID. This is **full-catalogue retrieval**, not ranking within logged candidate groups.

Validation contains 31,393 impressions and 48,488 clicked candidate occurrences. A positive is *eligible* only if it is in the catalogue and not in that impression's history. There are 30,319 such occurrences, so eligible-positive coverage is **62.53%**. The Phase 1C availability-only figure was 30,539 (62.98%); the 220 difference comes from history exclusion. There are 10,185 impressions without an eligible positive. Eligible macro recall excludes those impressions; all-positive macro recall includes every impression with a click, counting unavailable and excluded positives as misses. Micro recall pools hits and denominators across impressions. Catalogue coverage is distinct returned IDs divided by 47,367. No unexposed article is labeled negative.

## Validation results

| Strategy | Micro eligible R@10 | Micro eligible R@50 | Micro eligible R@100 | Micro eligible R@200 | Micro eligible R@500 | Micro all R@100 | Micro all R@500 | Catalogue coverage @500 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Click count | 0.188% | 1.296% | 2.804% | 5.970% | 12.745% | 1.753% | 7.969% | 1.075% |
| Exposure count | 0.310% | 0.633% | 2.002% | 4.848% | 9.308% | 1.252% | 5.820% | 1.077% |
| Smoothed CTR, alpha 100 | 0.020% | 3.173% | **5.419%** | 8.302% | **14.222%** | **3.388%** | **8.893%** | 1.066% |

At K=100, smoothed CTR has macro eligible recall 5.703% and macro all-positive recall 3.593%. The complete macro and micro table for all K is in `retrieval_metrics.csv`. The selected baseline is **smoothed CTR with alpha 100**, chosen by highest validation micro all-positive Recall@100. Grid values were alpha 1, 10, 100 and 1000. Selection and its reported validation score use the same split, so the score may be optimistic; the reserved test remains untouched.

## Bias and latency

The exposure tail is the bottom 80% of eligible article IDs by temporal-train exposure count, with ID tie-breaking. At K=500, click count and exposure count retrieve **zero** tail IDs across all validation queries. Smoothed CTR retrieves **five** tail IDs; only about 1% of its recommendation slots are in the tail. The top 1% by exposure fill 71.81% of click-count slots and 94.70% of exposure-count slots at K=500, versus 14.98% for smoothed CTR. All three models have low catalogue coverage because they return nearly the same list to every user; history exclusion creates only small variations.

Warm in-memory top-500 ID generation has median/p95 latency of about 0.035/0.057 ms for click count, 0.035/0.067 ms for exposure count and 0.033/0.046 ms for smoothed CTR on this run. These timings exclude artifact loading, title lookup and service overhead. Results are descriptive for this machine and query loop.

## Limitations

MIND contains logged exposures rather than exhaustive relevance judgments. Full-catalogue recall treats only clicked logged candidates as known positives, so retrieval of other useful articles cannot be measured here. First observation is not publication time or proof of article availability. The static popularity counts ignore changing trends; later models should preserve the same history-exclusion policy and validation boundary. No test metrics, content model, neural model or frontend were produced.
