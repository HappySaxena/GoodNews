from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from pulserank.content import ArticleFeatures, ContentModel
from pulserank.popularity import PopularityModel


def features(tmp_path):
    path = tmp_path / "news.parquet"
    rows = [
        {"news_id": "N1", "title": "green garden", "abstract": "plants grow", "category": "home", "subcategory": "garden"},
        {"news_id": "N2", "title": "green plants", "abstract": "", "category": "home", "subcategory": "garden"},
        {"news_id": "N3", "title": "football match", "abstract": "team wins", "category": "sports", "subcategory": "football"},
        {"news_id": "N4", "title": "football team", "abstract": "", "category": "", "subcategory": ""},
    ]
    pq.write_table(pa.Table.from_pylist(rows), path)
    return ArticleFeatures.fit(path, frozenset(r["news_id"] for r in rows), max_features=100)


def model(tmp_path, strategy="weighted", weight=.5):
    item = features(tmp_path)
    pop = PopularityModel("clicks", {"N3": (2, 2)}, .2, frozenset(item.ids), item.titles)
    return ContentModel(item, pop, strategy, weight, batch_size=2)


def test_train_only_features_missing_abstract_and_unknown_category(tmp_path):
    f = features(tmp_path)
    assert f.text.shape[0] == 4
    assert "N2" in f.missing_abstract
    assert f.categories["N4"] == "[missing]"
    assert f.encoder.transform([["unseen", "unseen"]]).nnz == 0
    path = tmp_path / "artifact"
    f.save(path, train_end="2019-11-13")
    loaded = ArticleFeatures.load(path)
    assert loaded.ids == f.ids
    assert loaded.text.shape == f.text.shape


def test_unseen_metadata_does_not_fit_vocabulary_or_categories(tmp_path):
    path = tmp_path / "news.parquet"
    pq.write_table(pa.Table.from_pylist([
        {"news_id": "N1", "title": "garden plants", "abstract": "green", "category": "home", "subcategory": "garden"},
        {"news_id": "N2", "title": "garden flowers", "abstract": "green", "category": "home", "subcategory": "garden"},
        {"news_id": "N9", "title": "secretuniquetoken", "abstract": "", "category": "future", "subcategory": "future"},
    ]), path)
    f = ArticleFeatures.fit(path, frozenset({"N1", "N2"}), max_features=100)
    assert f.ids == ["N1", "N2"]
    assert "secretuniquetoken" not in f.vectorizer.vocabulary_
    assert "future" not in f.encoder.categories_[0]


def test_profile_exclusion_fallback_and_details(tmp_path):
    m = model(tmp_path)
    assert m.is_fallback([])
    assert m.recommend_ids([], 2) == m.fallback.recommend_ids([], 2)
    ranked = m.recommend(["N1"], 2)
    assert "N1" not in [r["article_id"] for r in ranked]
    assert all({"article_id", "title", "score", "text_similarity", "category_affinity"} <= set(r) for r in ranked)
    assert not m.is_fallback(["N1"])
    assert m.is_fallback(["N999"])


def test_strategies_batch_and_deterministic_ties(tmp_path):
    base = model(tmp_path)
    models = {name: ContentModel(base.features, base.fallback, name) for name in ("text", "category", "weighted")}
    output = base.recommend_many_batch([["N1"], [], ["N999"]], 2, models)
    for name, m in models.items():
        recommendations, latencies = output[name]
        assert recommendations == [m.recommend_ids(h, 2) for h in (["N1"], [], ["N999"])]
        assert len(latencies) == 3
    scores = np.asarray([.5, .5, .1, .5], dtype=np.float32)
    assert ContentModel._top_indices(scores, 2).tolist() == [0, 1]
    with pytest.raises(ValueError, match="weight"):
        ContentModel(base.features, base.fallback, "weighted", 2)
