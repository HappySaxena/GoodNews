"""Verify saved feature rows preserve whole logged impression groups and labels."""
from pathlib import Path

import pyarrow.parquet as pq

root = Path("data/processed/ranking")
for partition in ("train", "validation"):
    features = pq.ParquetFile(root / partition / "features.parquet")
    groups = pq.ParquetFile(root / partition / "groups.parquet")
    if features.num_row_groups != groups.num_row_groups:
        raise ValueError("feature and group row-group counts differ")
    checked_groups = checked_rows = checked_clicks = 0
    for rg in range(features.num_row_groups):
        f = features.read_row_group(rg, columns=["impression_key", "position", "label"])
        g = groups.read_row_group(rg, columns=["impression_key", "group_size", "positive_count"])
        keys, positions, labels = (f.column(i).to_pylist() for i in range(3))
        group_keys, sizes, positives = (g.column(i).to_pylist() for i in range(3))
        cursor = 0
        for key, size, positive_count in zip(group_keys, sizes, positives):
            end = cursor + size
            if keys[cursor:end] != [key] * size or positions[cursor:end] != list(range(size)):
                raise ValueError(f"broken candidate order or group {key}")
            if sum(labels[cursor:end]) != positive_count:
                raise ValueError(f"changed labels in {key}")
            cursor = end
            checked_groups += 1
            checked_clicks += positive_count
        if cursor != len(keys):
            raise ValueError("orphan candidate rows")
        checked_rows += len(keys)
    if checked_rows != features.metadata.num_rows or checked_groups != groups.metadata.num_rows:
        raise ValueError("incomplete ranking dataset")
    print(f"{partition}: {checked_groups} whole groups, {checked_rows} candidates, {checked_clicks} clicks")
