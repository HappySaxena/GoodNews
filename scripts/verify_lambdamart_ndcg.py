"""Reproduce LightGBM NDCG using logged row-order tie handling."""
import json
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq

report = Path("reports/ranking")
summary = json.loads((report / "lambdamart_summary.json").read_text())
scores = np.load(report / "lambdamart_validation_scores.npy")
labels = pq.read_table("data/processed/ranking/validation/features.parquet", columns=["label"]).column(0).to_numpy()
sizes = pq.read_table("data/processed/ranking/validation/groups.parquet", columns=["group_size"]).column(0).to_numpy()
if len(scores) != len(labels) or sizes.sum() != len(scores):
    raise ValueError("candidate or group row mismatch")
sums = {5: 0., 10: 0.}
ties = 0
cursor = 0
for size in sizes:
    score, y = scores[cursor:cursor+size], labels[cursor:cursor+size]
    ties += int(len(np.unique(score)) != size)
    order = np.argsort(-score, kind="stable")
    positives = int(y.sum())
    for k in sums:
        take, ideal_count = min(k, size), min(k, positives)
        ideal = (1/np.log2(np.arange(2, ideal_count+2))).sum()
        sums[k] += (y[order[:take]]/np.log2(np.arange(2, take+2))).sum()/ideal if ideal else 0.
    cursor += size
result = {"groups_with_score_ties": ties, "groups": len(sizes), "stable_row_order_ndcg_5": sums[5]/len(sizes),
          "stable_row_order_ndcg_10": sums[10]/len(sizes),
          "built_in_ndcg_5": summary["selected_configuration"]["built_in_ndcg_5"],
          "built_in_ndcg_10": summary["selected_configuration"]["built_in_ndcg_10"],
          "existing_article_id_tiebreak_ndcg_5": summary["selected_configuration"]["existing_ndcg_5"],
          "existing_article_id_tiebreak_ndcg_10": summary["selected_configuration"]["existing_ndcg_10"]}
if abs(result["stable_row_order_ndcg_10"]-result["built_in_ndcg_10"]) > 1e-7 or abs(result["stable_row_order_ndcg_5"]-result["built_in_ndcg_5"]) > 1e-7:
    raise ValueError("LightGBM built-in NDCG was not reproduced")
(report / "lambdamart_ndcg_verification.json").write_text(json.dumps(result, indent=2)+"\n", encoding="utf-8")
print(json.dumps(result, indent=2))
