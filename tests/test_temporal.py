from datetime import datetime, timedelta

import pytest

from pulserank.temporal import earliest_observations, eligible_articles, split_at_timestamp, training_feedback_before, validate_partition


def row(source, number, minute, history=(), candidates=("N1",), labels=(1,)):
    return {"split": source, "impression_key": f"{source}:{number}", "impression_id": str(number),
            "user_id": "U1", "timestamp": datetime(2019, 11, 9) + timedelta(minutes=minute),
            "history": list(history), "candidate_ids": list(candidates), "labels": list(labels)}


def test_chronological_split_and_timestamp_ties():
    rows = [row("train", i, minute) for i, minute in enumerate([4, 0, 2, 3, 3], 1)]
    train, validation = split_at_timestamp(rows, 0.6)
    assert len(train) == 4
    assert [r["timestamp"] for r in train] == sorted(r["timestamp"] for r in train)
    assert max(r["timestamp"] for r in train) < min(r["timestamp"] for r in validation)
    validate_partition(train, validation, [row("dev", 1, 5)])


def test_split_disjointness_and_chronology_failures():
    train = [row("train", 1, 0)]
    validation = [row("train", 2, 1)]
    test = [row("dev", 1, 2)]
    validate_partition(train, validation, test)
    with pytest.raises(ValueError, match="overlap"):
        validate_partition(train, train, test)
    with pytest.raises(ValueError, match="chronology"):
        validate_partition(train, validation, [row("dev", 1, 1)])


def test_group_integrity_and_preserved_history():
    impression = row("train", 1, 0, history=("N0",), candidates=("N1", "N2"), labels=(0, 1))
    assert impression["history"] == ["N0"]
    validate_partition([impression], [row("train", 2, 1)], [row("dev", 1, 2)])
    impression["labels"] = [1]
    with pytest.raises(ValueError, match="length mismatch"):
        validate_partition([impression], [row("train", 2, 1)], [row("dev", 1, 2)])


def test_eligibility_uses_past_evidence_and_excludes_same_time():
    records = [row("train", 1, 0, history=("N0",), candidates=("N1",)),
               row("train", 2, 1, history=("N2",), candidates=("N3",))]
    first = earliest_observations(records)
    assert eligible_articles(first, records[1]["timestamp"]) == {"N0", "N1"}
    assert "N2" not in eligible_articles(first, records[1]["timestamp"])
    assert "N3" not in eligible_articles(first, records[1]["timestamp"])


def test_feedback_excludes_same_time_and_future_labels():
    records = [row("train", 1, 0, candidates=("N1",), labels=(1,)),
               row("train", 2, 1, candidates=("N1", "N2"), labels=(0, 1)),
               row("train", 3, 2, candidates=("N2",), labels=(1,))]
    assert training_feedback_before(records, records[1]["timestamp"], training_end=records[2]["timestamp"]) == {"N1": {"exposures": 1, "clicks": 1}}
    assert training_feedback_before(records, records[2]["timestamp"], training_end=records[2]["timestamp"]) == {
        "N1": {"exposures": 2, "clicks": 1}, "N2": {"exposures": 1, "clicks": 1}}
    with pytest.raises(ValueError, match="original train"):
        training_feedback_before([row("dev", 1, 0)], records[2]["timestamp"], training_end=records[2]["timestamp"])
    with pytest.raises(ValueError, match="training partition"):
        training_feedback_before(records, records[2]["timestamp"], training_end=records[1]["timestamp"])
