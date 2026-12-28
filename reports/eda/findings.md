# Phase 1B findings

All behavioral and click measures below use the MIND-small **train** split. The dev split is used only for structure, timestamp coverage and predefined overlap checks. See `summary.json` and the CSV files for complete measured values.

## Overview and quality

- Train has 50,000 users, 51,282 metadata articles, 156,965 impressions, 5,843,444 exposed candidates and 236,344 clicks. CTR is 4.0446%; 5,607,100 exposed candidates have label 0, or 23.72 per positive. These are exposed nonclicks, not unexposed negatives.
- 2,666 train articles have an empty abstract. Other tracked metadata fields and candidate/history metadata references have no missing values. Median title length is 10 words and median abstract length is 24 words.

## Users and impressions

- Median impressions per user is 2 (p90 6). Median historical click length per impression is 19 (p90 78); 2.063% of impressions have empty history, and 1.784% of users have at least one empty-history impression.
- Median candidates per impression is 24 (p90 91), and median positives is 1 (p90 3). No train impression has zero clicks. This is a property of the recorded MIND-small rows and could reflect dataset construction; avoid treating it as a deployment expectation.
- The most common top clicked category per user is `news` (17,420 users), followed by `sports` (6,665). This is descriptive and reflects both exposure mix and preference. Category CTR tables provide the exposure denominator.

## Articles and category mix

- `news` (15,774) and `sports` (14,510) are the largest metadata categories. `news` has 1,591,038 exposures at 4.3624% CTR; `sports` has 592,226 exposures at 4.7585% CTR. These observed CTRs are confounded by placement and audience selection.
- Only 20,288 train metadata articles were exposed; 30,994 were not exposed in the logged train impressions. Among exposed articles, median exposure count is 7 and p99 is about 5,857. The top 1% of exposed articles receive 32.52% of exposures. Per-article CTR is especially noisy at low exposure.

## Time, cold start and sparsity

- Train impression timestamps cover 2019-11-09 00:00:19 to 2019-11-14 23:59:13. Dev covers 2019-11-15 00:00:01 to 2019-11-15 23:58:03, with no overlap. Train daily exposures range from 520,041 to 1,231,673; daily category counts are in `train_daily_categories.csv`. These are interaction timestamps, not article publication times.
- Train and dev share 5,943 users; 44,057 dev users are unseen in train. They share 28,460 metadata article IDs; 13,956 dev metadata articles (32.90%) are unseen in train. The dev cohort therefore tests substantial user and article cold start. No dev click labels were read for this analysis.
- There are 4,988,584 distinct exposed train user/article pairs among 2,564,100,000 possible pairs, giving observed exposure density 0.1946%. This denominator is a theoretical matrix size; unexposed pairs are unknown, not negative feedback.

## Implications for later phases

Evaluate within original impression groups and preserve the train/dev chronological boundary. Provide cold-start paths for unseen users and articles. Use exposure-aware metrics and avoid interpreting raw category or article CTR as causal preference. No transformations or models were fitted in this phase.
