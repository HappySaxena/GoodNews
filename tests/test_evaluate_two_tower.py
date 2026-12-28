import pytest

from pulserank.popularity import PopularityModel
from pulserank.retrieval_eval import RetrievalAccumulator


def test_full_metric_denominators_and_history_exclusion():
    acc = RetrievalAccumulator(frozenset({"a", "b"}), ks=(1, 2))
    acc.add(["a"], ["a", "b", "c"], [1, 1, 1], ["b"], 1.0)
    row = acc.finish()[0]
    assert row["all_positives"] == 3
    assert row["eligible_positives"] == 1
    assert row["micro_recall_all"] == pytest.approx(1 / 3)
    assert row["micro_recall_eligible"] == 1


def test_popularity_fallback_excludes_history():
    model = PopularityModel("clicks", {"a": (2, 2), "b": (1, 1)}, .5,
                            frozenset({"a", "b"}), {})
    assert model.recommend_ids(["a"], 2) == ["b"]
