"""Stream Phase 5A ranking tables, preserving complete logged impression groups."""
from __future__ import annotations

import json
import hashlib
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from pulserank.ranking_features import (FEATURE_SCHEMA, GROUP_SCHEMA, MODEL_FEATURES,
                                        ArticleStore, HistoricalState, RankingFeatureBuilder,
                                        feature_schema_document)

NUMERIC = ("tfidf_cosine", "category_affinity", "subcategory_affinity", "history_length",
           "unique_history_categories", "prior_exposures", "prior_clicks", "smoothed_historical_ctr",
           "log1p_prior_exposures", "log1p_prior_clicks", "title_length", "abstract_length",
           "hour_of_day", "hours_since_first_observed")
HIST_BINS = {
    "tfidf_cosine": [0, .001, .01, .05, .1, .2, .4, .6, .8, 1.01],
    "category_affinity": [0, .001, .05, .1, .25, .5, .75, 1.01],
    "history_length": [0, 1, 6, 21, 51, 101, 501, 100000],
    "prior_exposures": [0, 1, 2, 6, 21, 101, 1001, 10000000],
    "smoothed_historical_ctr": [0, .01, .02, .04, .06, .1, .2, .5, 1.01],
    "title_length": [0, 1, 6, 11, 16, 21, 31, 1000],
    "abstract_length": [0, 1, 11, 31, 61, 101, 201, 10000],
}


def _sha256(path: Path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


class RunningSummary:
    def __init__(self):
        self.candidates = self.clicks = self.groups = self.empty_histories = 0
        self.history_contains_candidate = 0
        self.missing = Counter()
        self.category = Counter()
        self.stats = {name: {"count": 0, "sum": 0.0, "sum_sq": 0.0, "min": None, "max": None} for name in NUMERIC}
        self.hist = {name: np.zeros(len(edges) - 1, dtype=np.int64) for name, edges in HIST_BINS.items()}
        self.group_sizes = []
        self.tie_groups = self.max_tie_group = 0

    def update_rows(self, rows):
        self.candidates += len(rows)
        self.clicks += sum(row["label"] for row in rows)
        self.history_contains_candidate += sum(row["history_contains_candidate"] for row in rows)
        self.missing["article_metadata"] += sum(row["missing_article_metadata"] for row in rows)
        self.missing["abstract"] += sum(row["missing_abstract"] for row in rows)
        self.missing["first_observation"] += sum(row["missing_first_observation"] for row in rows)
        self.category.update(row["category"] for row in rows)
        for name in NUMERIC:
            values = np.fromiter((row[name] for row in rows if row[name] is not None), dtype=np.float64)
            if not len(values):
                continue
            s = self.stats[name]
            s["count"] += len(values)
            s["sum"] += float(values.sum())
            s["sum_sq"] += float(np.dot(values, values))
            smallest, largest = float(values.min()), float(values.max())
            s["min"] = smallest if s["min"] is None else min(s["min"], smallest)
            s["max"] = largest if s["max"] is None else max(s["max"], largest)
            if name in self.hist:
                self.hist[name] += np.histogram(values, bins=HIST_BINS[name])[0]

    def finish(self):
        numeric = {}
        for name, s in self.stats.items():
            n = s["count"]
            mean = s["sum"] / n if n else None
            numeric[name] = {"count": n, "missing": self.candidates - n, "mean": mean,
                             "std": float(np.sqrt(max(0, s["sum_sq"] / n - mean * mean))) if n else None,
                             "min": s["min"], "max": s["max"]}
        return {"impressions": self.groups, "candidates": self.candidates, "clicks": self.clicks,
                "nonclicks": self.candidates - self.clicks,
                "ctr": self.clicks / self.candidates if self.candidates else None,
                "negative_to_positive_ratio": (self.candidates - self.clicks) / self.clicks if self.clicks else None,
                "empty_history_impressions": self.empty_histories,
                "history_contains_candidate_rows": self.history_contains_candidate,
                "timestamp_tie_groups": self.tie_groups, "largest_timestamp_group": self.max_tie_group,
                "group_size_min": min(self.group_sizes), "group_size_median": float(np.median(self.group_sizes)),
                "group_size_max": max(self.group_sizes),
                "missing": dict(self.missing), "numeric": numeric,
                "histograms": {name: {"edges": edges, "counts": self.hist[name].tolist()} for name, edges in HIST_BINS.items()},
                "top_categories": self.category.most_common(10)}


def impression_timestamp_groups(path: Path):
    """Carry timestamp ties across Parquet batch boundaries."""
    group, last, seen = [], None, set()
    for batch in pq.ParquetFile(path).iter_batches(batch_size=512,
            columns=["impression_key", "timestamp", "history", "candidate_ids", "labels"]):
        keys, stamps, histories, candidates, labels = (batch.column(i).to_pylist() for i in range(5))
        for key, stamp, history, ids, y in zip(keys, stamps, histories, candidates, labels):
            if key in seen or len(ids) != len(y) or not ids:
                raise ValueError("duplicate impression key or invalid candidate group")
            seen.add(key)
            if last is not None and stamp < last:
                raise ValueError("impressions are not chronologically sorted")
            if group and stamp != last:
                yield group
                group = []
            group.append({"impression_key": key, "timestamp": stamp, "history": history or [],
                          "candidate_ids": ids, "labels": y})
            last = stamp
    if group:
        yield group


def write_partition(source: Path, destination: Path, partition: str, builder: RankingFeatureBuilder,
                    *, update_after_group: bool, batch_target: int = 50_000):
    if partition not in ("train", "validation") or source.parent.name != partition:
        raise ValueError("ranking input must be a temporal train or validation impression file")
    destination.mkdir(parents=True, exist_ok=True)
    summary = RunningSummary()
    rows_buffer, groups_buffer = [], []
    with pq.ParquetWriter(destination / "features.parquet", FEATURE_SCHEMA, compression="zstd") as feature_writer, \
         pq.ParquetWriter(destination / "groups.parquet", GROUP_SCHEMA, compression="zstd") as group_writer:
        for group in impression_timestamp_groups(source):
            summary.tie_groups += len(group) > 1
            summary.max_tie_group = max(summary.max_tie_group, len(group))
            for impression in group:
                key, stamp = impression["impression_key"], impression["timestamp"]
                history, ids, labels = impression["history"], impression["candidate_ids"], impression["labels"]
                if not key.startswith("train:") or any(label not in (0, 1) for label in labels):
                    raise ValueError("invalid original-train impression or label")
                features = builder.build_candidates(history, ids, stamp)
                rows_buffer.extend({"partition": partition, "impression_key": key,
                                    "position": position, "news_id": nid, "timestamp": stamp,
                                    "label": label, **item}
                                   for position, (nid, label, item) in enumerate(zip(ids, labels, features)))
                groups_buffer.append({"partition": partition, "impression_key": key,
                                      "timestamp": stamp, "group_size": len(ids), "positive_count": sum(labels)})
                summary.groups += 1
                summary.empty_histories += not history
                summary.group_sizes.append(len(ids))
            # No row in this timestamp group sees another row's exposure or label.
            if update_after_group:
                builder.state.observe_timestamp_group(group)
            if len(rows_buffer) >= batch_target:
                feature_writer.write_table(pa.Table.from_pylist(rows_buffer, schema=FEATURE_SCHEMA))
                group_writer.write_table(pa.Table.from_pylist(groups_buffer, schema=GROUP_SCHEMA))
                summary.update_rows(rows_buffer)
                rows_buffer.clear(); groups_buffer.clear()
            if summary.groups % 20_000 < len(group):
                print(f"{partition}: {summary.groups} impression groups", flush=True)
        if rows_buffer:
            feature_writer.write_table(pa.Table.from_pylist(rows_buffer, schema=FEATURE_SCHEMA))
            group_writer.write_table(pa.Table.from_pylist(groups_buffer, schema=GROUP_SCHEMA))
            summary.update_rows(rows_buffer)
    return summary.finish()


def _charts(stats: dict, report: Path):
    for feature in HIST_BINS:
        fig, ax = plt.subplots(figsize=(8, 4))
        labels = [f"{a:g}–{b:g}" for a, b in zip(HIST_BINS[feature][:-1], HIST_BINS[feature][1:])]
        for partition in ("train", "validation"):
            counts = np.asarray(stats[partition]["histograms"][feature]["counts"], dtype=np.float64)
            ax.plot(range(len(counts)), counts / counts.sum() if counts.sum() else counts,
                    marker="o", label=partition)
        ax.set_xticks(range(len(labels)), labels, rotation=35, ha="right")
        ax.set(ylabel="Fraction of candidate rows", title=feature)
        ax.legend(); fig.tight_layout(); fig.savefig(report / f"{feature}.png", dpi=140); plt.close(fig)


def prepare(processed=Path("data/processed"), content_root=Path("artifacts/content"),
            output=Path("data/processed/ranking"), report=Path("reports/ranking"),
            stats_root=Path("artifacts/ranking")):
    split = json.loads((processed / "temporal/split_metadata.json").read_text(encoding="utf-8"))
    if split["chronology_violations"] or split["splits"]["train"]["timestamp_max"] >= split["validation_cutoff_first_impression"]:
        raise ValueError("invalid Phase 1C train/validation chronology")
    articles = ArticleStore.load(content_root, processed / "train/news.parquet")
    state = HistoricalState()
    builder = RankingFeatureBuilder(articles, state)
    train = write_partition(processed / "temporal/train/impressions.parquet", output / "train", "train", builder,
                            update_after_group=True)
    if train["impressions"] != split["splits"]["train"]["impressions"] or train["candidates"] != split["splits"]["train"]["candidates"] or train["clicks"] != split["splits"]["train"]["clicks"]:
        raise ValueError("ranking train row/group/label counts differ from Phase 1C")
    from datetime import datetime
    cutoff = datetime.fromisoformat(split["splits"]["train"]["timestamp_max"])
    state_meta = state.save(stats_root, cutoff)
    frozen = (state.total_exposures, state.total_clicks, len(state.first_observed))
    validation = write_partition(processed / "temporal/validation/impressions.parquet", output / "validation", "validation", builder,
                                 update_after_group=False)
    if frozen != (state.total_exposures, state.total_clicks, len(state.first_observed)):
        raise ValueError("validation changed frozen historical state")
    if validation["impressions"] != split["splits"]["validation"]["impressions"] or validation["candidates"] != split["splits"]["validation"]["candidates"] or validation["clicks"] != split["splits"]["validation"]["clicks"]:
        raise ValueError("ranking validation row/group/label counts differ from Phase 1C")
    schema = feature_schema_document()
    schema["source_preprocessing"] = str(content_root).replace("\\", "/")
    schema["source_preprocessing_sha256"] = {
        name: _sha256(content_root / name) for name in
        ("tfidf.joblib", "category_encoder.joblib", "article_text.npz", "article_categories.npz", "article_index.parquet")}
    schema["train_cutoff_stats"] = str(stats_root / "train_cutoff_stats.parquet").replace("\\", "/")
    output.mkdir(parents=True, exist_ok=True)
    (output / "feature_schema.json").write_text(json.dumps(schema, indent=2) + "\n", encoding="utf-8")
    report.mkdir(parents=True, exist_ok=True)
    result = {"train": train, "validation": validation,
              "preprocessing": {"train_fitted_articles": articles.train_fitted_article_count,
                                "new_metadata_articles_transformed_without_refit": articles.transformed_new_article_count,
                                "feature_dimensions": articles.text.shape[1],
                                "categorical_dimensions": articles.category_matrix.shape[1]},
              "historical_state": state_meta, "model_features_ordered": list(MODEL_FEATURES),
              "reserved_test_evaluated": False, "ranking_model_trained": False}
    (report / "summary.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    _charts(result, report)
    return {"train": {k: train[k] for k in ("impressions", "candidates", "clicks", "ctr")},
            "validation": {k: validation[k] for k in ("impressions", "candidates", "clicks", "ctr")},
            "historical_state": state_meta}
