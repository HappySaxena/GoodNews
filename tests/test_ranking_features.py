from datetime import datetime, timedelta

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from pulserank.content import ArticleFeatures
from pulserank.ingest import IMP_SCHEMA
from pulserank.prepare_ranking import impression_timestamp_groups, write_partition
from pulserank.ranking_features import ArticleStore, HistoricalState, RankingFeatureBuilder


def fixture_articles(tmp_path):
    rows = [
        {"news_id": "A", "title": "Common news story", "abstract": "Common detail", "category": "news", "subcategory": "local"},
        {"news_id": "B", "title": "Common sports story", "abstract": "Common detail", "category": "sports", "subcategory": "football"},
        {"news_id": "C", "title": "Common news update", "abstract": "", "category": "news", "subcategory": "local"},
    ]
    news = tmp_path / "news.parquet"
    pq.write_table(pa.Table.from_pylist(rows), news)
    features = ArticleFeatures.fit(news, frozenset({"A", "B"}))
    return ArticleStore(features, rows)


def impression(key, stamp, history, ids, labels):
    return {"split": "train", "impression_key": key, "impression_id": key.split(":")[1],
            "user_id": "private", "timestamp": stamp, "history": history,
            "candidate_ids": ids, "labels": labels}


def test_point_in_time_counts_ties_and_first_observation(tmp_path):
    articles = fixture_articles(tmp_path)
    state = HistoricalState()
    builder = RankingFeatureBuilder(articles, state)
    t0 = datetime(2020, 1, 1, 10)
    first = [impression("train:1", t0, [], ["A"], [1]),
             impression("train:2", t0, [], ["A"], [0])]
    before = builder.build_candidates([], ["A"], t0)[0]
    assert before["prior_exposures"] == before["prior_clicks"] == 0
    assert before["smoothed_historical_ctr"] == .04
    assert before["missing_first_observation"]
    state.observe_timestamp_group(first)
    next_row = builder.build_candidates([], ["A"], t0 + timedelta(hours=1))[0]
    assert next_row["prior_exposures"] == 2
    assert next_row["prior_clicks"] == 1
    assert next_row["smoothed_historical_ctr"] == (1 + 100 * .5) / 102
    assert next_row["hours_since_first_observed"] == 1


def test_future_labels_do_not_change_earlier_features(tmp_path):
    articles = fixture_articles(tmp_path)
    t0 = datetime(2020, 1, 1, 10)
    state = HistoricalState()
    builder = RankingFeatureBuilder(articles, state)
    previous = builder.build_candidates(["A"], ["B"], t0)
    future = impression("train:3", t0 + timedelta(hours=1), ["A"], ["B"], [1])
    assert previous == builder.build_candidates(["A"], ["B"], t0)
    assert "label" not in previous[0] and "user_id" not in previous[0]
    state.observe_timestamp_group([future])
    # Earlier feature creation never consulted future labels.
    assert previous[0]["prior_clicks"] == 0


def test_unknown_article_empty_history_and_new_metadata(tmp_path):
    builder = RankingFeatureBuilder(fixture_articles(tmp_path), HistoricalState())
    stamp = datetime(2020, 1, 1, 10)
    unknown = builder.build_candidates([], ["Z"], stamp)[0]
    assert unknown["tfidf_cosine"] == 0 and unknown["category_affinity"] == 0
    assert unknown["missing_article_metadata"] and unknown["missing_abstract"]
    assert unknown["category"] == "[unknown]" and unknown["hours_since_first_observed"] is None
    override = {"Z": {"title": "Common news story", "abstract": "Common detail", "category": "news", "subcategory": "local"}}
    transformed = builder.build_candidates(["A"], ["Z"], stamp, metadata_overrides=override)[0]
    assert transformed["tfidf_cosine"] > 0
    assert transformed["category_affinity"] == transformed["subcategory_affinity"] == 1
    assert not transformed["missing_article_metadata"]


def test_grouping_across_batch_boundary_and_serving_parity(tmp_path):
    articles = fixture_articles(tmp_path)
    t0 = datetime(2020, 1, 1, 10)
    source = tmp_path / "train" / "impressions.parquet"
    source.parent.mkdir()
    rows = [impression(f"train:{i}", t0, [], ["A"], [i % 2]) for i in range(513)]
    rows.append(impression("train:513", t0 + timedelta(hours=1), ["A"], ["A"], [1]))
    pq.write_table(pa.Table.from_pylist(rows, schema=IMP_SCHEMA), source)
    groups = list(impression_timestamp_groups(source))
    assert [len(group) for group in groups] == [513, 1]
    state = HistoricalState()
    output = tmp_path / "ranking_train"
    summary = write_partition(source, output, "train", RankingFeatureBuilder(articles, state), update_after_group=True, batch_target=100)
    table = pq.read_table(output / "features.parquet", columns=["impression_key", "prior_exposures", "prior_clicks", "label"]).to_pandas()
    assert len(table) == 514 and summary["timestamp_tie_groups"] == 1
    assert table.iloc[512].prior_exposures == 0
    assert table.iloc[513].prior_exposures == 513
    assert table.iloc[513].prior_clicks == sum(i % 2 for i in range(513))
    assert pq.read_table(output / "groups.parquet").num_rows == 514
    state.save(tmp_path / "stats", t0 + timedelta(hours=1))
    serving = RankingFeatureBuilder(articles, HistoricalState.load(tmp_path / "stats"))
    stamp = t0 + timedelta(hours=2)
    assert RankingFeatureBuilder(articles, state).build_candidates(["A"], ["B", "C"], stamp) == serving.build_candidates(["A"], ["B", "C"], stamp)


def test_validation_labels_never_update_frozen_features(tmp_path):
    articles = fixture_articles(tmp_path)
    t0 = datetime(2020, 1, 1, 10)
    state = HistoricalState()
    state.observe_timestamp_group([impression("train:0", t0, [], ["A"], [1])])
    source = tmp_path / "validation" / "impressions.parquet"
    source.parent.mkdir()
    rows = [impression("train:1", t0 + timedelta(hours=1), [], ["A"], [1]),
            impression("train:2", t0 + timedelta(hours=2), [], ["A"], [0])]
    pq.write_table(pa.Table.from_pylist(rows, schema=IMP_SCHEMA), source)
    summary = write_partition(source, tmp_path / "out", "validation", RankingFeatureBuilder(articles, state), update_after_group=False)
    table = pq.read_table(tmp_path / "out" / "features.parquet", columns=["prior_exposures", "prior_clicks", "label"]).to_pandas()
    assert table.prior_exposures.tolist() == [1, 1]
    assert table.prior_clicks.tolist() == [1, 1]
    assert table.label.tolist() == [1, 0]
    assert state.total_exposures == state.total_clicks == 1
    assert summary["clicks"] == 1
