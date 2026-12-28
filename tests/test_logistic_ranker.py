import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from pulserank.pointwise_ranker import (CATEGORICAL, MODEL_FEATURES, NUMERIC,
                                        LogisticRanker, RankingPreprocessor,
                                        baseline_scores, new_classifier)
from pulserank.ranking_eval import GroupAccumulator, pointwise_metrics, rank_one_group


def feature_frame():
    rows = []
    for i in range(20):
        row = {name: float(i % 4) for name in NUMERIC}
        row["hours_since_first_observed"] = None if i % 3 == 0 else float(i)
        row["category"] = "news" if i % 2 else "sports"
        row["subcategory"] = "local" if i % 2 else "football"
        row["label"] = int(i % 3 == 0)
        rows.append(row)
    return pd.DataFrame(rows)


def test_preprocessing_training_only_and_unknown_category(tmp_path):
    frame = feature_frame()
    path = tmp_path / "train.parquet"
    pq.write_table(pa.Table.from_pandas(frame, preserve_index=False), path)
    pre = RankingPreprocessor.fit_training(path, batch_size=7)
    assert set(pre.encoder.categories_[0]) == {"news", "sports"}
    assert pre.transform(frame).shape[0] == len(frame)
    unknown = frame.iloc[:1].copy()
    unknown["category"] = "new_validation_only"
    assert pre.transform(unknown).shape[1] == pre.transform(frame).shape[1]
    assert "new_validation_only" not in pre.encoder.categories_[0]


def test_model_save_load_and_serving_prediction(tmp_path):
    frame = feature_frame()
    path = tmp_path / "train.parquet"
    pq.write_table(pa.Table.from_pandas(frame, preserve_index=False), path)
    pre = RankingPreprocessor.fit_training(path)
    model = new_classifier(1e-4)
    model.partial_fit(pre.transform(frame), frame.label.to_numpy(), classes=np.array([0, 1]))
    ranker = LogisticRanker(pre, model, schema_sha256="synthetic", alpha=1e-4)
    before = ranker.predict_proba(frame.iloc[:3].drop(columns="label"))
    ranker.save(tmp_path / "model")
    after = LogisticRanker.load(tmp_path / "model").predict_proba(frame.iloc[:3].drop(columns="label"))
    assert np.allclose(before, after)
    assert np.all((0 <= after) & (after <= 1))
    with pytest.raises(ValueError, match="missing ranking features"):
        ranker.predict_proba([{"category": "news"}])


def test_group_ranking_metrics_ties_short_lists_and_undefined_auc():
    row = rank_one_group(["B", "A", "C"], [1, 0, 0], [.5, .5, .1])
    assert row["top_ids"] == ["A", "B", "C"]
    assert row["mrr"] == .5
    assert row["precision_5"] == pytest.approx(1 / 3)
    assert row["group_auc"] == .75  # tie earns half a win
    none = rank_one_group(["A", "B"], [0, 0], [.9, .1])
    assert none["mrr"] == none["ndcg_5"] == 0
    assert none["group_auc"] is None
    acc = GroupAccumulator()
    acc.add(row); acc.add(none)
    summary = acc.finish()
    assert summary["groups"] == 2 and summary["defined_auc_groups"] == 1
    assert summary["mrr"] == .25


def test_baseline_scores_and_pointwise_metrics():
    frame = feature_frame()
    frame["tfidf_cosine"] = .2
    frame["category_affinity"] = .6
    frame["subcategory_affinity"] = .2
    frame["smoothed_historical_ctr"] = .04
    scores = baseline_scores(frame)
    assert np.allclose(scores["category_affinity"], .4)
    assert np.allclose(scores["weighted_content"], .75 * .2 + .25 * .4)
    result = pointwise_metrics([0, 1], [.2, .8])
    assert result["roc_auc"] == result["pr_auc"] == 1.0
    assert result["log_loss"] > 0 and result["brier_score"] > 0
