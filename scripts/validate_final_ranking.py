"""Verify every held-out saved feature group against original impression order."""
import pyarrow.parquet as pq

source = pq.ParquetFile("data/processed/temporal/test/impressions.parquet")
features = pq.ParquetFile("data/processed/ranking/test/features.parquet")
groups = pq.ParquetFile("data/processed/ranking/test/groups.parquet")
if features.num_row_groups != groups.num_row_groups:
    raise ValueError("feature and group partitions differ")

def original():
    for batch in source.iter_batches(batch_size=256, columns=["impression_key", "history", "candidate_ids", "labels"]):
        keys, histories, ids, labels = (batch.column(i).to_pylist() for i in range(4))
        yield from zip(keys, histories, ids, labels)

def saved():
    for rg in range(features.num_row_groups):
        f = features.read_row_group(rg, columns=["impression_key", "position", "news_id", "label"]).to_pandas()
        g = groups.read_row_group(rg, columns=["impression_key", "group_size", "positive_count"]).to_pandas()
        cursor = 0
        for item in g.itertuples(index=False):
            part = f.iloc[cursor:cursor+item.group_size]
            yield item, part
            cursor += item.group_size
        if cursor != len(f):
            raise ValueError("orphan feature rows")

original_iter = original()
saved_iter = saved()
count = candidates = clicks = 0
for key, history, ids, labels in original_iter:
    item, part = next(saved_iter)
    if (item.impression_key != key or item.group_size != len(ids) or item.positive_count != sum(labels)
        or part.impression_key.tolist() != [key]*len(ids)
        or part.position.tolist() != list(range(len(ids)))
        or part.news_id.tolist() != ids or part.label.tolist() != labels):
        raise ValueError(f"held-out candidate order or label changed in {key}")
    count += 1; candidates += len(ids); clicks += sum(labels)
try:
    next(saved_iter)
    raise ValueError("extra saved groups")
except StopIteration:
    pass
if (count, candidates, clicks) != (73152, 2740998, 111383):
    raise ValueError("held-out totals differ")
print(f"verified {count} groups, {candidates} candidate rows and {clicks} labels")
