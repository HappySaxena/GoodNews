"""Verify written temporal Parquet files against ingested impression groups."""
from pathlib import Path

import pyarrow.parquet as pq

from pulserank.temporal import validate_partition

root = Path("data/processed")
parts = {name: pq.read_table(root / "temporal" / name / "impressions.parquet").to_pylist()
         for name in ("train", "validation", "test")}
validate_partition(parts["train"], parts["validation"], parts["test"])
for name, rows in parts.items():
    path = root / "temporal" / name / "candidates.parquet"
    batches = pq.ParquetFile(path).iter_batches(batch_size=100_000, columns=["impression_key", "position", "news_id", "label"])
    candidates = (item for batch in batches for item in batch.to_pylist())
    count = 0
    for impression in rows:
        for position, (news_id, label) in enumerate(zip(impression["candidate_ids"], impression["labels"])):
            candidate = next(candidates)
            if (candidate["impression_key"], candidate["position"], candidate["news_id"], candidate["label"]) != (
                impression["impression_key"], position, news_id, label
            ):
                raise ValueError(f"{name}: candidate group mismatch")
            count += 1
    if next(candidates, None) is not None or count != pq.ParquetFile(path).metadata.num_rows:
        raise ValueError(f"{name}: extra candidate rows")
    print(f"{name}: {len(rows)} impressions, {count} candidates; groups and order verified")
original_train = pq.read_table(root / "train/impressions.parquet", columns=["impression_key"]).column(0).to_pylist()
original_dev = pq.read_table(root / "dev/impressions.parquet", columns=["impression_key"]).column(0).to_pylist()
if set(original_train) != {r["impression_key"] for r in parts["train"] + parts["validation"]}:
    raise ValueError("original train impression coverage mismatch")
if set(original_dev) != {r["impression_key"] for r in parts["test"]}:
    raise ValueError("original dev impression coverage mismatch")
print("source coverage and chronology verified")
