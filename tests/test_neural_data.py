import json

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from pulserank.content import ArticleFeatures
from pulserank.neural_data import TwoTowerDataset, collate_examples, fit_compact_articles, load_article_index, prepare_training_examples


def test_compact_svd_uses_only_train_known_sparse_articles(tmp_path):
    news = tmp_path / "news.parquet"
    pq.write_table(pa.Table.from_pylist([
        {"news_id": "N1", "title": "garden green apple", "abstract": "", "category": "home", "subcategory": "garden"},
        {"news_id": "N2", "title": "garden green flower", "abstract": "", "category": "home", "subcategory": "garden"},
        {"news_id": "N3", "title": "garden blue apple", "abstract": "", "category": "home", "subcategory": "garden"},
        {"news_id": "N9", "title": "future secret", "abstract": "", "category": "future", "subcategory": "future"},
    ]), news)
    content = tmp_path / "content"
    ArticleFeatures.fit(news, frozenset({"N1", "N2", "N3"}), max_features=100).save(content, train_end="2019-11-13")
    result = fit_compact_articles(content, tmp_path / "compact", dimensions=2, seed=3)
    matrix = np.load(tmp_path / "compact" / "article_features.npy")
    assert matrix.shape == (4, 2 + result["category_dimensions"])
    assert np.all(matrix[0] == 0)
    assert "N9" not in load_article_index(tmp_path / "compact")


def test_sampling_multiple_positives_history_and_reproducibility(tmp_path):
    articles = tmp_path / "articles"
    articles.mkdir()
    (articles / "article_ids.json").write_text(json.dumps(["N1", "N2", "N3", "N4"]))
    train = tmp_path / "temporal" / "train"
    train.mkdir(parents=True)
    path = train / "impressions.parquet"
    rows = [
        {"split": "train", "history": ["N1"], "candidate_ids": ["N1", "N2", "N3", "N4", "N5"], "labels": [0, 1, 1, 0, 0]},
        {"split": "train", "history": [], "candidate_ids": ["N2", "N3"], "labels": [1, 0]},
        {"split": "train", "history": [], "candidate_ids": ["N2", "N3"], "labels": [1, 1]},
    ]
    pq.write_table(pa.Table.from_pylist(rows), path)
    a = prepare_training_examples(path, articles, tmp_path / "out1", seed=7)
    b = prepare_training_examples(path, articles, tmp_path / "out2", seed=7)
    assert a == b
    assert a["positive_occurrences"] == 5
    assert a["examples"] == 3
    assert a["discarded_no_negative"] == 2
    assert a["empty_original_histories"] == 2
    assert a["history_excluded_negatives"] == 1
    assert a["unknown_negative_articles"] == 1
    dataset = TwoTowerDataset(tmp_path / "out1")
    assert len(dataset) == 3
    assert all(int(dataset[i][2][0]) != int(dataset[i][1]) for i in range(3))
    assert all(int(dataset[i][2][0]) == load_article_index(articles)["N4"] for i in (0, 1))
    np.testing.assert_array_equal(np.load(tmp_path / "out1" / "negative_indices.npy"),
                                  np.load(tmp_path / "out2" / "negative_indices.npy"))
    batch = collate_examples([dataset[0], dataset[2]])
    assert batch["history"].shape == (2, 1)
    assert batch["history_mask"].tolist() == [[True], [False]]
    assert batch["negative_mask"].shape == (2, 4)


def test_validation_partition_rejected(tmp_path):
    articles = tmp_path / "articles"
    articles.mkdir()
    (articles / "article_ids.json").write_text("[]")
    path = tmp_path / "temporal" / "validation" / "impressions.parquet"
    path.parent.mkdir(parents=True)
    pq.write_table(pa.table({"split": ["train"], "history": [[]], "candidate_ids": [["N1"]], "labels": [[1]]}), path)
    with pytest.raises(ValueError, match="temporal/train"):
        prepare_training_examples(path, articles, tmp_path / "out")
