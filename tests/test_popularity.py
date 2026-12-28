from datetime import datetime

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from pulserank.ingest import IMP_SCHEMA
from pulserank.popularity import PopularityModel, fit_training_counts
from pulserank.retrieval_eval import evaluate_retrieval


def model(strategy="clicks", alpha=10):
    return PopularityModel(strategy, {"N1": (10, 4), "N2": (10, 2)}, .2,
                           frozenset({"N1", "N2", "N3"}), {"N1": "One", "N2": "Two", "N3": "Three"}, alpha)


def test_scores_smoothing_and_cold_start():
    assert model("clicks").score("N3") == 0
    assert model("exposures").score("N3") == 0
    smooth = model("smoothed_ctr")
    assert smooth.score("N1") == pytest.approx((4 + 10 * .2) / 20)
    assert smooth.score("N3") == pytest.approx(.2)
    with pytest.raises(ValueError, match="positive"):
        model("smoothed_ctr", alpha=0)


def test_eligibility_history_exclusion_titles_and_tie_break():
    m = PopularityModel("clicks", {"N2": (2, 1), "N1": (2, 1), "N4": (3, 3)}, .1,
                        frozenset({"N1", "N2", "N3"}), {"N1": "One", "N2": "Two"})
    assert m.recommend_ids([], 3) == ["N1", "N2", "N3"]
    assert m.recommend(["N1"], 2) == [{"article_id": "N2", "title": "Two", "score": 1.0},
                                     {"article_id": "N3", "title": "", "score": 0.0}]


def test_fit_counts(tmp_path):
    path = tmp_path / "candidates.parquet"
    pq.write_table(pa.table({"news_id": ["N1", "N1", "N2"], "label": [1, 0, 0]}), path)
    counts, ctr = fit_training_counts(path)
    assert counts == {"N1": (2, 1), "N2": (1, 0)}
    assert ctr == pytest.approx(1 / 3)


def test_metric_denominators_and_empty_eligible(tmp_path):
    path = tmp_path / "validation.parquet"
    base = {"split": "train", "impression_id": "1", "user_id": "U1", "timestamp": datetime(2019, 1, 1)}
    rows = [
        {**base, "impression_key": "train:1", "history": [], "candidate_ids": ["N1", "N9"], "labels": [1, 1]},
        {**base, "impression_key": "train:2", "history": [], "candidate_ids": ["N9"], "labels": [1]},
        {**base, "impression_key": "train:3", "history": ["N1"], "candidate_ids": ["N1"], "labels": [1]},
    ]
    pq.write_table(pa.Table.from_pylist(rows, schema=IMP_SCHEMA), path)
    result = evaluate_retrieval(path, model(), ks=(1,), tail_ids=frozenset({"N3"}))["rows"][0]
    assert result["all_positives"] == 4
    assert result["eligible_positives"] == 1
    assert result["impressions_without_eligible_positive"] == 2
    assert result["eligible_positive_coverage"] == pytest.approx(.25)
    assert result["micro_recall_eligible"] == 1
    assert result["macro_recall_eligible"] == 1
    assert result["micro_recall_all"] == pytest.approx(.25)
    assert result["macro_recall_all"] == pytest.approx(1 / 6)
