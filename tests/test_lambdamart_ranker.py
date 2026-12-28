import numpy as np
import pandas as pd
import pytest

from pulserank.lambdamart_ranker import LambdaMARTRanker
from pulserank.ranking_eval import rank_one_group
from pulserank.train_lambdamart_ranker import validate_groups


def fixtures():
    frame = pd.DataFrame({"impression_key": ["a", "a", "b", "b", "b"],
                          "position": [0, 1, 0, 1, 2], "label": [1, 0, 0, 1, 0]})
    groups = pd.DataFrame({"impression_key": ["a", "b"], "group_size": [2, 3], "positive_count": [1, 1]})
    return frame, groups


def test_group_sizes_and_complete_binary_pairs():
    frame, groups = fixtures()
    sizes, audit = validate_groups(frame, groups)
    assert sizes.tolist() == [2, 3]
    assert audit["candidate_rows"] == 5
    assert audit["informative_groups"] == 2


@pytest.mark.parametrize("change", ["size", "key", "position", "label"])
def test_group_integrity_rejects_corruption(change):
    frame, groups = fixtures()
    if change == "size": groups.loc[0, "group_size"] = 3
    if change == "key": frame.loc[1, "impression_key"] = "b"
    if change == "position": frame.loc[1, "position"] = 2
    if change == "label": frame.loc[0, "label"] = 0
    with pytest.raises(ValueError): validate_groups(frame, groups)


def test_ranking_metric_binary_gain_and_score_semantics():
    row = rank_one_group(["n1", "n2", "n3"], [1, 0, 0], [.8, .2, .1])
    assert row["ndcg_5"] == 1
    assert row["ndcg_10"] == 1
    assert row["mrr"] == 1
    assert row["group_auc"] == 1
    with pytest.raises(TypeError, match="not click probabilities"):
        LambdaMARTRanker().predict_proba(pd.DataFrame())
