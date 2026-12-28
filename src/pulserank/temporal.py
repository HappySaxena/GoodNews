"""Phase 1C chronological MIND-small split and conservative availability audit."""
from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from pulserank.ingest import CAND_SCHEMA, IMP_SCHEMA


def split_at_timestamp(impressions: list[dict], fraction: float = 0.8):
    """Sort by impression time; put the entire boundary timestamp in train."""
    if not 0 < fraction < 1 or len(impressions) < 2:
        raise ValueError("need at least two impressions and a fraction between 0 and 1")
    ordered = sorted(impressions, key=lambda r: (r["timestamp"], r["impression_key"]))
    target = max(1, min(len(ordered) - 1, round(len(ordered) * fraction)))
    cutoff = ordered[target - 1]["timestamp"]
    boundary = target
    while boundary < len(ordered) and ordered[boundary]["timestamp"] == cutoff:
        boundary += 1
    if boundary == len(ordered):
        # A giant tie group can straddle the desired boundary. Keep it wholly
        # in validation if it would otherwise leave no validation impressions.
        while boundary > 0 and ordered[boundary - 1]["timestamp"] == cutoff:
            boundary -= 1
    if boundary in (0, len(ordered)):
        raise ValueError("no chronological split possible: all timestamps tie")
    return ordered[:boundary], ordered[boundary:]


def earliest_observations(impressions: list[dict]) -> dict[str, datetime]:
    """First timestamp an ID appears in a supplied history or exposed set."""
    first = {}
    for row in impressions:
        stamp = row["timestamp"]
        for nid in (*row["history"], *row["candidate_ids"]):
            if nid not in first or stamp < first[nid]:
                first[nid] = stamp
    return first


def eligible_articles(first: dict[str, datetime], cutoff: datetime) -> set[str]:
    """Only IDs observed strictly before the first held-out impression."""
    return {nid for nid, stamp in first.items() if stamp < cutoff}


def training_feedback_before(train_rows: list[dict], cutoff: datetime, *, training_end: datetime) -> dict[str, dict[str, int]]:
    """Exposure/click counts strictly before cutoff from training impressions only.

    This is a future feature primitive, not a fitted transformation. The
    training_end guard rejects validation rows, whose source split is also
    called "train" in the original MIND files.
    """
    counts = {}
    for row in train_rows:
        if row["split"] != "train":
            raise ValueError("feedback features require original train source")
        if row["timestamp"] > training_end:
            raise ValueError("feedback row exceeds training partition boundary")
        if row["timestamp"] >= cutoff:
            continue
        for nid, label in zip(row["candidate_ids"], row["labels"]):
            item = counts.setdefault(nid, {"exposures": 0, "clicks": 0})
            item["exposures"] += 1
            item["clicks"] += label
    return counts


def validate_partition(train: list[dict], validation: list[dict], test: list[dict]):
    groups = [set(row["impression_key"] for row in part) for part in (train, validation, test)]
    if any(len(group) != len(part) for group, part in zip(groups, (train, validation, test))):
        raise ValueError("duplicate impression key within partition")
    if groups[0] & groups[1] or groups[0] & groups[2] or groups[1] & groups[2]:
        raise ValueError("impression keys overlap across partitions")
    if not all(row["impression_key"].startswith("train:") for row in train + validation):
        raise ValueError("train/validation contains a non-train source key")
    if not all(row["impression_key"].startswith("dev:") for row in test):
        raise ValueError("test contains a non-dev source key")
    if max(row["timestamp"] for row in train) >= min(row["timestamp"] for row in validation):
        raise ValueError("train/validation chronology violation")
    if max(row["timestamp"] for row in validation) >= min(row["timestamp"] for row in test):
        raise ValueError("validation/test chronology violation")
    for part in (train, validation, test):
        for row in part:
            if len(row["candidate_ids"]) != len(row["labels"]):
                raise ValueError("candidate/label length mismatch")


def _write_partition(path: Path, rows: list[dict]):
    path.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(rows, schema=IMP_SCHEMA), path / "impressions.parquet", compression="zstd")
    with pq.ParquetWriter(path / "candidates.parquet", CAND_SCHEMA, compression="zstd") as writer:
        batch = []
        for row in rows:
            for position, (nid, label) in enumerate(zip(row["candidate_ids"], row["labels"])):
                batch.append({"split": row["split"], "impression_key": row["impression_key"],
                              "position": position, "news_id": nid, "label": label})
            if len(batch) >= 100_000:
                writer.write_table(pa.Table.from_pylist(batch, schema=CAND_SCHEMA))
                batch.clear()
        if batch:
            writer.write_table(pa.Table.from_pylist(batch, schema=CAND_SCHEMA))


def _stats(rows: list[dict], *, labels: bool) -> dict:
    result = {"impressions": len(rows), "users": len({r["user_id"] for r in rows}),
              "candidates": sum(len(r["candidate_ids"]) for r in rows),
              "empty_histories": sum(not r["history"] for r in rows),
              "timestamp_min": min(r["timestamp"] for r in rows).isoformat(),
              "timestamp_max": max(r["timestamp"] for r in rows).isoformat()}
    if labels:
        result["clicks"] = sum(sum(r["labels"]) for r in rows)
    return result


def run_split(processed: Path = Path("data/processed"), output: Path = Path("data/processed/temporal")) -> dict:
    original_train = pq.read_table(processed / "train/impressions.parquet").to_pylist()
    original_dev = pq.read_table(processed / "dev/impressions.parquet").to_pylist()
    train, validation = split_at_timestamp(original_train)
    test = sorted(original_dev, key=lambda r: (r["timestamp"], r["impression_key"]))
    validate_partition(train, validation, test)
    if len(train) + len(validation) != len(original_train) or len(test) != len(original_dev):
        raise ValueError("split lost impressions")
    source = json.loads((processed / "ingestion_summary.json").read_text(encoding="utf-8"))
    if sum(len(r["candidate_ids"]) for r in train + validation) != source["train"]["candidates"]:
        raise ValueError("train candidate count differs from ingestion")
    if sum(len(r["candidate_ids"]) for r in test) != source["dev"]["candidates"]:
        raise ValueError("test candidate count differs from ingestion")

    # Validation eligibility only uses training-side evidence. Test eligibility
    # may also use validation histories and exposures, never validation labels.
    train_first = earliest_observations(train)
    pretest_first = earliest_observations(train + validation)
    val_cutoff = validation[0]["timestamp"]
    test_cutoff = test[0]["timestamp"]
    val_eligible = eligible_articles(train_first, val_cutoff)
    test_eligible = eligible_articles(pretest_first, test_cutoff)
    if not val_eligible <= set(train_first) or not test_eligible <= set(pretest_first):
        raise ValueError("eligible pool contains future-only article")
    val_positives = [nid for r in validation for nid, label in zip(r["candidate_ids"], r["labels"]) if label == 1]
    val_eligible_positives = sum(nid in val_eligible for nid in val_positives)
    test_candidates = sum(len(r["candidate_ids"]) for r in test)
    test_eligible_candidates = sum(nid in test_eligible for r in test for nid in r["candidate_ids"])
    train_news = set(pq.read_table(processed / "train/news.parquet", columns=["news_id"]).column(0).to_pylist())
    dev_news = set(pq.read_table(processed / "dev/news.parquet", columns=["news_id"]).column(0).to_pylist())
    for name, rows in (("train", train), ("validation", validation), ("test", test)):
        _write_partition(output / name, rows)
    availability = pa.schema([("news_id", pa.string()), ("first_observed_at", pa.timestamp("us")),
                              ("eligible_validation", pa.bool_()), ("eligible_test", pa.bool_())])
    all_first = earliest_observations(train + validation + test)
    pq.write_table(pa.Table.from_pylist([
        {"news_id": nid, "first_observed_at": all_first.get(nid),
         "eligible_validation": nid in val_eligible, "eligible_test": nid in test_eligible}
        for nid in sorted(train_news | dev_news)], schema=availability), output / "article_eligibility.parquet", compression="zstd")
    metadata = {
        "method": "sorted original train impressions; earliest approximately 80%, ties kept together in train; original dev reserved as test",
        "target_train_fraction": 0.8, "actual_train_fraction": len(train) / len(original_train),
        "validation_cutoff_first_impression": val_cutoff.isoformat(),
        "test_cutoff_first_impression": test_cutoff.isoformat(),
        "eligibility_rule": "article ID must appear in history or exposed candidates at an impression timestamp strictly before evaluation cutoff; this is first observation, not publication time",
        "feature_cutoff_rule": "training impression: labels/exposures from strictly earlier train timestamps only; validation: train observations only; test: train observations only for label-derived popularity/CTR; no same-time, validation, or test labels as features",
        "preprocessing_rule": "fit transforms on train only; apply unchanged to validation and test",
        "chronology_violations": [],
        "splits": {"train": _stats(train, labels=True), "validation": _stats(validation, labels=True), "test": _stats(test, labels=False)},
        "article_availability": {"known_before_validation": len(val_eligible), "known_before_test": len(test_eligible),
                                 "train_metadata_never_observed_prevalidation": len(train_news - val_eligible),
                                 "all_metadata_never_observed_pretest": len((train_news | dev_news) - test_eligible),
                                 "validation_positive_candidates": len(val_positives),
                                 "validation_eligible_positive_candidates": val_eligible_positives,
                                 "validation_eligible_positive_coverage": val_eligible_positives / len(val_positives) if val_positives else None,
                                 "test_candidate_references": test_candidates,
                                 "test_eligible_candidate_references": test_eligible_candidates,
                                 "test_eligible_candidate_fraction": test_eligible_candidates / test_candidates if test_candidates else None},
    }
    output.mkdir(parents=True, exist_ok=True)
    (output / "split_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    return metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--processed", type=Path, default=Path("data/processed"))
    parser.add_argument("--output", type=Path, default=Path("data/processed/temporal"))
    args = parser.parse_args()
    print(json.dumps(run_split(args.processed, args.output), indent=2))


if __name__ == "__main__":
    main()
