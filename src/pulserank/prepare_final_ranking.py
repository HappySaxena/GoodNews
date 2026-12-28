"""Build held-out logged ranking features with frozen train feedback state."""
from __future__ import annotations

import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from pulserank.content import ArticleFeatures
from pulserank.ranking_features import ArticleStore, HistoricalState, RankingFeatureBuilder, FEATURE_SCHEMA, GROUP_SCHEMA

SOURCE = Path("data/processed/temporal/test/impressions.parquet")
OUT = Path("data/processed/ranking/test")


def load_test_article_store():
    train_rows = pq.read_table("data/processed/train/news.parquet",
                               columns=["news_id", "title", "abstract", "category", "subcategory"]).to_pylist()
    dev_rows = pq.read_table("data/processed/dev/news.parquet",
                             columns=["news_id", "title", "abstract", "category", "subcategory"]).to_pylist()
    merged = {row["news_id"]: row for row in dev_rows}
    merged.update({row["news_id"]: row for row in train_rows})
    return ArticleStore(ArticleFeatures.load(Path("artifacts/content")), list(merged.values()))


def main():
    if not Path("reports/final/frozen_configuration.json").exists():
        raise RuntimeError("freeze Phase 7 configuration before test feature preparation")
    OUT.mkdir(parents=True, exist_ok=True)
    store = load_test_article_store()
    state = HistoricalState.load(Path("artifacts/ranking"))
    before = (state.total_exposures, state.total_clicks, len(state.first_observed))
    builder = RankingFeatureBuilder(store, state)
    rows, groups = [], []
    seen_groups = seen_rows = clicks = unsupported = 0
    with pq.ParquetWriter(OUT / "features.parquet", FEATURE_SCHEMA, compression="zstd") as feature_writer, \
         pq.ParquetWriter(OUT / "groups.parquet", GROUP_SCHEMA, compression="zstd") as group_writer:
        def flush():
            if rows:
                feature_writer.write_table(pa.Table.from_pylist(rows, schema=FEATURE_SCHEMA))
                group_writer.write_table(pa.Table.from_pylist(groups, schema=GROUP_SCHEMA))
                rows.clear(); groups.clear()
        for batch in pq.ParquetFile(SOURCE).iter_batches(batch_size=256,
                columns=["impression_key", "timestamp", "history", "candidate_ids", "labels"]):
            keys, stamps, histories, candidates, label_groups = (batch.column(i).to_pylist() for i in range(5))
            for key, stamp, history, ids, labels in zip(keys, stamps, histories, candidates, label_groups):
                if not key.startswith("dev:") or not ids or len(ids) != len(labels):
                    raise ValueError("invalid original held-out impression")
                history = history or []
                # Only history, candidate IDs, timestamp and permitted metadata enter feature construction.
                features = builder.build_candidates(history, ids, stamp)
                unsupported += sum(item["missing_article_metadata"] for item in features)
                rows.extend({"partition": "test", "impression_key": key, "position": position,
                             "news_id": nid, "timestamp": stamp, "label": label, **item}
                            for position, (nid, label, item) in enumerate(zip(ids, labels, features)))
                groups.append({"partition": "test", "impression_key": key, "timestamp": stamp,
                               "group_size": len(ids), "positive_count": sum(labels)})
                seen_groups += 1; seen_rows += len(ids); clicks += sum(labels)
            if len(rows) >= 50_000:
                flush()
            if seen_groups and seen_groups % 10000 < 256:
                print(f"prepared {seen_groups} held-out groups", flush=True)
        flush()
    after = (state.total_exposures, state.total_clicks, len(state.first_observed))
    if before != after or seen_groups != 73152 or seen_rows != 2740998:
        raise ValueError("test group counts or frozen state differ")
    result = {"impressions": seen_groups, "candidates": seen_rows, "clicks": clicks,
              "unsupported_metadata_candidate_rows": unsupported,
              "frozen_state_unchanged": True, "fit_on_test": False,
              "source": str(SOURCE), "feature_schema": "data/processed/ranking/feature_schema.json"}
    Path("reports/final/test_ranking_preparation.json").write_text(json.dumps(result, indent=2)+"\n", encoding="utf-8")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
