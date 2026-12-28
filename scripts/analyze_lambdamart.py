"""Validation-only cold-start and paired ranking-case analysis."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from pulserank.ranking_eval import GroupAccumulator, rank_one_group

report = Path("reports/ranking")
columns = ["impression_key", "news_id", "label", "history_length", "missing_first_observation"]
frame = pq.read_table("data/processed/ranking/validation/features.parquet", columns=columns).to_pandas()
groups = pq.read_table("data/processed/ranking/validation/groups.parquet", columns=["impression_key", "group_size"]).to_pandas()
lm = np.load(report / "lambdamart_validation_scores.npy")
pointwise = np.load(report / "lightgbm_validation_probabilities.npy")
if len(lm) != len(frame) or len(pointwise) != len(frame):
    raise ValueError("comparison rows differ")
acc = {model: {segment: GroupAccumulator() for segment in ("any_new_article", "all_previously_observed")}
       for model in ("lambdamart", "pointwise_lightgbm")}
cases = {name: [] for name in ("lambdamart_better", "pointwise_better", "both_miss_top10")}
cursor = 0
for group in groups.itertuples(index=False):
    end = cursor + group.group_size
    part = frame.iloc[cursor:end]
    if len(part) != group.group_size or not (part.impression_key == group.impression_key).all():
        raise ValueError("group boundary mismatch")
    segment = "any_new_article" if part.missing_first_observation.any() else "all_previously_observed"
    results = {}
    for name, score in (("lambdamart", lm), ("pointwise_lightgbm", pointwise)):
        result = rank_one_group(part.news_id.tolist(), part.label.to_numpy(), score[cursor:end])
        acc[name][segment].add(result)
        results[name] = result
    lm_hit = results["lambdamart"]["ndcg_10"] > 0
    pw_hit = results["pointwise_lightgbm"]["ndcg_10"] > 0
    kind = "lambdamart_better" if lm_hit and not pw_hit else "pointwise_better" if pw_hit and not lm_hit else "both_miss_top10" if not lm_hit and not pw_hit else None
    if kind and len(cases[kind]) < 3:
        cases[kind].append({"impression_key": group.impression_key, "history_length": int(part.history_length.iloc[0]),
                            "candidate_count": int(group.group_size),
                            "clicked_ids": part.news_id[part.label == 1].tolist(),
                            "lambdamart_top10": results["lambdamart"]["top_ids"][:10],
                            "pointwise_top10": results["pointwise_lightgbm"]["top_ids"][:10]})
    cursor = end
if cursor != len(frame):
    raise ValueError("orphan candidate rows")
segments = [{"model": name, "segment": segment, **value.finish()} for name, by_segment in acc.items() for segment, value in by_segment.items()]
pd.DataFrame(segments).to_csv(report / "lambdamart_cold_start_segments.csv", index=False)
(report / "lambdamart_paired_cases.json").write_text(json.dumps(cases, indent=2)+"\n", encoding="utf-8")
