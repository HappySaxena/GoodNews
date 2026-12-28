# Phase 5A: Leakage-Safe Ranking Feature Engineering

## Dataset and scope

Phase 5A builds ranking features for **every logged exposed candidate** in the Phase 1C temporal-train and temporal-validation impressions. The tables retain the split-qualified impression key (which contains the original impression ID), original candidate position, article ID, impression timestamp and binary click label. They contain both clicked and exposed nonclicked candidates in complete impression groups. There is no retrieval-model candidate filtering, no invented label for an unexposed article, and no raw user ID column. The original MIND dev final test remains untouched; no ranker is trained.

`data/processed/ranking/{train,validation}/features.parquet` contains one row per logged candidate. Matching `groups.parquet` files contain one row per impression with its group size and positive count, in the same order as feature rows. `feature_schema.json` defines ordered model feature names and Arrow types; identifiers, timestamp and label are excluded from future model inputs. `artifacts/ranking/train_cutoff_stats.parquet` stores the frozen train-cutoff article counts and first observed times for validation and serving. The frozen Phase 2B TF-IDF vocabulary/IDF and category encoder are reused. Metadata for additional articles is transformed with those fitted objects without refitting them.

## Point-in-time rules

Training impressions are streamed in chronological order. All impressions with the same timestamp are built from one unchanged prior state, even when a timestamp group crosses a Parquet batch boundary. Only after every feature row in the group is built are that group's candidate exposures, clicks and article observations committed. Thus a training row sees exposure and click counts from **strictly earlier timestamp groups**, never its own or another tied impression's labels. The global CTR prior for smoothing is cumulative train feedback from earlier groups; before any prior exposure, it is an explicitly predetermined **0.04**. The article smoothed CTR uses alpha **100**: `(prior_clicks + 100 * prior_global_ctr) / (prior_exposures + 100)`. Log features are `log1p` of the same prior counts.

Validation uses the final temporal-train state frozen at the training cutoff. Validation exposures, labels and first observations do not update feature state. History-derived text/category features use only each impression's original ordered pre-impression click history. There is no reconstruction of individual historical click times. First article observation is based on earlier train histories or exposures; it is a conservative observation proxy, **not publication time**. An article first seen in the current timestamp group has missing age for that group. Validation articles never observed in temporal train retain a missing-age indicator even if they appear earlier within validation.

## Feature definitions and defaults

The numerical features are TF-IDF cosine similarity between a candidate and the L2-normalized sum of known historical article vectors; category and subcategory match fractions among history articles with known metadata; original history length; number of distinct known historical categories; candidate-in-history flag; prior article exposure/click counts; smoothed historical CTR; log1p prior counts; whitespace-token title and abstract lengths; missing-abstract flag; hour of impression day; hours since first **prior** observation; and missing-observation and missing-metadata flags. Category and subcategory strings are retained as categorical features for a later train-only encoding step. No neural retrieval score or supervised source feature is included.

Unknown articles without metadata receive zero text and affinity scores, zero title/abstract length, unknown category/subcategory strings, a missing-abstract flag and a missing-metadata flag. Unknown prior feedback counts are zero. Missing first-observation age is null plus an explicit indicator. Empty histories get zero content affinity and similarity, zero history length, and no inferred user identity. `RankingFeatureBuilder.build_candidates` supports serving on newly retrieved candidate IDs with optional metadata overrides transformed by the frozen vectorizer and encoder. Training and serving use the same function and feature order.

The TF-IDF and category transforms were fitted in Phase 2B on temporal-train-known article metadata, which may include articles first observed later within temporal train. Static metadata availability before those observations is not established by MIND. This phase prevents **behavioral feedback** leakage with strict timestamp groups, but does not claim publication-time availability from the metadata. A future ranker must fit any additional categorical encoding or imputation on ranking train only.

## Measured output and validation

| Partition | Impression groups | Logged candidates | Clicks | Exposed nonclicks | CTR | Nonclicks per click | Group size min / median / max |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Temporal train | 125,572 | 4,579,191 | 187,856 | 4,391,335 | 4.102% | 23.38 | 2 / 24 / 299 |
| Temporal validation | 31,393 | 1,264,253 | 48,488 | 1,215,765 | 3.835% | 25.07 | 2 / 26 / 295 |

These row, group and label totals match Phase 1C. A separate full-table validator checked that all **156,965** saved groups remain contiguous, with positions `0..group_size-1` and unchanged positive counts. There were **20,377** train timestamp-tie groups and **5,353** validation tie groups; the largest group in either partition had six impressions. The point-in-time training state ended with exactly **4,579,191** exposures, **187,856** clicks and **47,367** observed article IDs. The fitted text representation has **30,000** terms and the categorical representation has **278** dimensions. Metadata for **3,915** additional original-train news IDs was transformed with frozen fitted objects for later candidates; no vocabulary, IDF or encoder was refitted.

| Candidate-level field | Train | Validation |
| --- | ---: | ---: |
| Missing article metadata | 0 | 0 |
| Missing abstract | 201,615 (4.403%) | 45,168 (3.573%) |
| Missing prior article observation | 15,825 (0.346%) | 375,506 (29.702%) |
| Candidate already in original click history | 13,329 | 1,085 |
| Zero prior article exposures | 16,833 | 383,855 |
| Empty-history impressions | 2,437 (1.941%) | 801 (2.552%) |

The high validation missing-observation and zero-prior-exposure counts are expected under the frozen train-cutoff state: new validation articles never receive validation-derived popularity or age features. Missing abstract is a metadata quality property, not an imputed article text. All candidate-level numerical features except age have zero nulls; age is null exactly where `missing_first_observation` is true. Category and subcategory strings are present for all candidate rows in this dataset. The validation click rate is reported for class balance only and was not used to construct validation input features.

| Feature distribution | Train mean (SD) | Validation mean (SD) |
| --- | ---: | ---: |
| TF-IDF cosine | 0.0199 (0.0298) | 0.0197 (0.0282) |
| Category affinity | 0.1588 (0.1946) | 0.1452 (0.1872) |
| Subcategory affinity | 0.0395 (0.0834) | 0.0358 (0.0787) |
| Original history length | 35.37 (42.50) | 36.02 (44.61) |
| Unique known history categories | 7.22 (3.47) | 7.23 (3.50) |
| Prior article exposures | 2,416.59 (2,897.22) | 656.76 (1,729.08) |
| Prior article clicks | 144.94 (349.78) | 25.64 (95.01) |
| Smoothed historical CTR | 0.0458 (0.0468) | 0.0415 (0.0178) |
| Title length, words | 10.86 (3.55) | 11.29 (3.59) |
| Abstract length, words | 25.60 (20.16) | 24.35 (18.68) |
| Hours since first prior observation, nonmissing only | 24.26 (22.88) | 38.93 (37.79) |

Candidate-weighted means are descriptive and give frequently exposed articles more weight. The lower validation mean prior counts reflect many candidates with no temporal-train exposure; it does not imply that validation interactions updated popularity. `summary.json` contains exact counts, min/max, standard deviations and fixed-bin histograms. The seven feature-distribution charts in `reports/ranking/` show train/validation shape differences without loading a dense user-item matrix.

The full suite passed **46 tests**, including synthetic point-in-time, timestamp-tie, future-label, unknown-article, empty-history, frozen-validation and training/serving-parity cases. `scripts/validate_ranking.py` checked all saved groups. A real validation impression with **21** candidates had exact feature parity between saved Parquet rows and a fresh serving builder using the frozen train-cutoff state. `notebooks/07_ranking_features.ipynb` executed all three code cells in process. `reports/ranking/summary.json`, the schema document and charts contain the measured outputs; no result is invented.

## Reproduction

```powershell
$env:PYTHONPATH=(Resolve-Path src).Path
python -m pulserank.ranking_features
python scripts/validate_ranking.py
python scripts/execute_ranking_notebook.py
python -m pytest -q
```

The notebook `notebooks/07_ranking_features.ipynb` reads only the saved train and validation feature summaries. This phase stops before ranking-model training and final-test evaluation.
