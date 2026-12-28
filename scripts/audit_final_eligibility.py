"""All-test-impression eligibility audit using the frozen pretest catalogue."""
import json
from pathlib import Path
import pyarrow.parquet as pq
from pulserank.popularity import load_eligible

eligible = load_eligible(Path("data/processed/temporal/article_eligibility.parquet"), "eligible_test")
source = pq.ParquetFile("data/processed/temporal/test/impressions.parquet")
groups = positives = eligible_positives = history_excluded = no_eligible = 0
for batch in source.iter_batches(batch_size=1000, columns=["history", "candidate_ids", "labels"]):
    histories, ids_groups, label_groups = (batch.column(i).to_pylist() for i in range(3))
    for history, ids, labels in zip(histories, ids_groups, label_groups):
        clicked = {nid for nid, label in zip(ids, labels) if label}
        available = clicked & eligible
        kept = available-set(history or [])
        positives += len(clicked); eligible_positives += len(kept)
        history_excluded += len(available)-len(kept)
        no_eligible += not kept; groups += 1
if groups != 73152:
    raise ValueError("original test impression count changed")
result = {"impressions": groups, "all_positive_ids": positives, "eligible_positive_ids_after_history_exclusion": eligible_positives,
          "eligible_positive_coverage": eligible_positives/positives, "history_excluded_positive_ids": history_excluded,
          "impressions_without_eligible_positive": no_eligible, "catalogue_size": len(eligible)}
Path("reports/final/test_eligibility_full.json").write_text(json.dumps(result, indent=2)+"\n", encoding="utf-8")
print(json.dumps(result, indent=2))
