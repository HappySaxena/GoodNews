import numpy as np
import pytest

from pulserank.evaluate_reranking import ordered_relevance
from pulserank.ranking_eval import rank_one_group
from pulserank.reranking import FeedReranker, FinalFeedService, RerankConfig, diversity_stats


def test_relevance_ties_and_duplicate_ids():
    reranker = FeedReranker(RerankConfig())
    ids = ["b", "a", "b", "c"]
    scores = [2., 2., 3., 1.]
    cats = ["x", "y", "x", "z"]
    assert reranker.rerank(ids, scores, cats) == [2, 1, 3]
    assert reranker.rerank(ids, scores, cats) == [2, 1, 3]


def test_mmr_normalizes_scores_and_handles_missing_vectors():
    ids = ["a", "b", "c"]
    scores = [100., 99., 98.]
    cats = ["x", "x", "y"]
    similarity = np.array([[1., .99, np.nan], [.99, 1., 0.], [np.nan, 0., 1.]])
    assert FeedReranker(RerankConfig("mmr", 1.)).rerank(ids, scores, cats, similarity) == [0, 1, 2]
    assert FeedReranker(RerankConfig("mmr", .5)).rerank(ids, scores, cats, similarity)[:2] == [0, 2]
    shifted = [x*1000+7 for x in scores]
    assert FeedReranker(RerankConfig("mmr", .5)).rerank(ids, shifted, cats, similarity)[:2] == [0, 2]


def test_vectorized_mmr_matches_direct_greedy_definition():
    rng = np.random.default_rng(42)
    for n in (10, 35):
        ids = [f"n{i:02d}" for i in range(n)]
        scores = rng.normal(size=n)
        raw = rng.uniform(0, 1, size=(n, n))
        similarity = (raw+raw.T)/2
        weight = .85
        normalized = (scores-scores.min())/(scores.max()-scores.min())
        expected = []
        remaining = set(range(n))
        for _ in range(min(20, n)):
            pick = min(remaining, key=lambda i: (-(weight*normalized[i]-(1-weight)*max((similarity[i, j] for j in expected), default=0)), ids[i]))
            expected.append(pick); remaining.remove(pick)
        actual = FeedReranker(RerankConfig("mmr", weight)).rerank(ids, scores, ["x"]*n, similarity, feed_size=20)
        assert actual == expected


def test_category_cap_and_relaxation():
    ids = [f"a{i}" for i in range(10)]
    scores = list(range(10, 0, -1))
    cats = ["x"]*8 + ["y"]*2
    order = FeedReranker(RerankConfig("category", max_per_category=2)).rerank(ids, scores, cats)
    assert order[:4] == [0, 1, 8, 9]
    assert len(order) == 10
    assert len(set(order)) == 10


def test_feed_sizes_and_metric_implementation():
    ids = [str(i) for i in range(20)]
    scores = np.linspace(1, 0, 20)
    labels = np.zeros(20, dtype=int); labels[3] = 1; labels[12] = 1
    reranker = FeedReranker(RerankConfig())
    for size in (10, 20):
        top = reranker.rerank(ids, scores, ["x"]*20, feed_size=size)
        order = top + [i for i in range(20) if i not in top]
        actual = ordered_relevance(labels, order)
        expected = rank_one_group(ids, labels, scores)
        for name in ("mrr", "ndcg_5", "ndcg_10", "precision_10"):
            assert actual[name] == pytest.approx(expected[name])
    for config in (RerankConfig("mmr", .7), RerankConfig("category", max_per_category=2)):
        model = FeedReranker(config)
        similarity = np.eye(20)
        assert model.rerank(ids, scores, ["x"]*20, similarity, feed_size=10) == model.rerank(ids, scores, ["x"]*20, similarity, feed_size=20)[:10]


def test_diversity_excludes_unavailable_vector_pairs():
    result = diversity_stats([0, 1, 2], ["a", "a", "b"],
                             np.array([[1., .5, np.nan], [.5, 1., np.nan], [np.nan, np.nan, np.nan]]),
                             [0, 12, 2])
    assert result["similarity_pairs"] == 1
    assert result["similarity_sum"] == .5
    assert result["unique_categories"] == 2
    assert result["long_tail_share"] == pytest.approx(2/3)


def test_final_feed_composes_retrieval_features_and_ranker():
    from scipy import sparse
    from types import SimpleNamespace
    ids = [f"a{i}" for i in range(20)]
    class Retriever:
        def recommend(self, history, k, allocation):
            return [{"article_id": nid, "title": nid} for nid in ids], {"quota_sets": set()}
    class Builder:
        def build_candidates(self, history, candidates, timestamp):
            return [{"category": "a" if i < 10 else "b"} for i, _ in enumerate(candidates)]
    class Ranker:
        def predict_scores(self, rows):
            return np.arange(len(rows), 0, -1, dtype=float)
    store = SimpleNamespace(index={nid: i for i, nid in enumerate(ids)}, text=sparse.eye(20, format="csr"))
    service = FinalFeedService(Retriever(), Builder(), Ranker(), FeedReranker(RerankConfig("category", max_per_category=2)), store)
    feed, diagnostics = service.recommend([], None, feed_size=10, candidate_count=100)
    assert len(feed) == 10
    assert [item["article_id"] for item in feed[:4]] == ["a0", "a1", "a10", "a11"]
    assert "quota_sets" not in diagnostics
