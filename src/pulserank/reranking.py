"""Deterministic relevance, MMR and category-capped feed ordering."""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class RerankConfig:
    strategy: str = "relevance"
    lambda_weight: float = 1.0
    max_per_category: int | None = None

    def __post_init__(self):
        if self.strategy not in ("relevance", "mmr", "category"):
            raise ValueError("unknown re-ranking strategy")
        if not 0 <= self.lambda_weight <= 1:
            raise ValueError("MMR lambda must be in [0,1]")
        if self.max_per_category is not None and self.max_per_category < 1:
            raise ValueError("category cap must be positive")
        if self.strategy == "category" and self.max_per_category is None:
            raise ValueError("category strategy requires a cap")


class FeedReranker:
    def __init__(self, config: RerankConfig):
        self.config = config

    def rerank(self, article_ids, relevance, categories, similarity=None, *, feed_size=10):
        if feed_size not in (10, 20):
            raise ValueError("feed size must be 10 or 20")
        if len(article_ids) != len(relevance) or len(article_ids) != len(categories):
            raise ValueError("candidate columns differ in length")
        scores = np.asarray(relevance, dtype=np.float64)
        if not np.isfinite(scores).all():
            raise ValueError("nonfinite relevance score")
        # Keep the strongest occurrence of each ID; ties retain its earliest row.
        best = {}
        for i, nid in enumerate(article_ids):
            if nid not in best or scores[i] > scores[best[nid]]:
                best[nid] = i
        indices = sorted(best.values(), key=lambda i: (-scores[i], str(article_ids[i])))
        n = len(indices)
        if not n:
            return []
        ids = [str(article_ids[i]) for i in indices]
        cats = [str(categories[i]) if categories[i] else "[unknown]" for i in indices]
        values = scores[indices]
        span = values.max() - values.min()
        normalized = (values - values.min()) / span if span else np.ones(n, dtype=np.float64)
        if similarity is not None:
            matrix = np.asarray(similarity, dtype=np.float64)
            if matrix.shape != (len(article_ids), len(article_ids)):
                raise ValueError("similarity shape differs")
            matrix = np.nan_to_num(matrix[np.ix_(indices, indices)], nan=0.0, posinf=0.0, neginf=0.0)
            matrix = np.clip(matrix, 0.0, 1.0)
        else:
            matrix = np.zeros((n, n), dtype=np.float64)
        chosen = []
        available = set(range(n))
        counts = {}
        limit = min(feed_size, n)
        if self.config.strategy in ("relevance", "mmr") and self.config.lambda_weight == 1:
            return indices[:limit]
        if self.config.strategy == "mmr":
            # Maintain each candidate's maximum similarity to the selected set.
            # Vectorized updates avoid a Python max operation for every pair.
            active = np.ones(n, dtype=bool)
            maximum = np.zeros(n, dtype=np.float64)
            id_array = np.asarray(ids)
            weight = self.config.lambda_weight
            for _ in range(limit):
                candidates = np.flatnonzero(active)
                utility = weight*normalized[candidates]-(1-weight)*maximum[candidates]
                pick = int(candidates[np.lexsort((id_array[candidates], -utility))[0]])
                chosen.append(pick)
                active[pick] = False
                maximum = np.maximum(maximum, matrix[:, pick])
            return [indices[i] for i in chosen]
        while len(chosen) < limit:
            eligible = [i for i in available if self.config.strategy != "category" or counts.get(cats[i], 0) < self.config.max_per_category]
            if not eligible:  # Relax the cap only when all remaining candidates violate it.
                eligible = list(available)
            pick = min(eligible, key=lambda i: (-normalized[i], ids[i]))
            chosen.append(pick); available.remove(pick)
            counts[cats[pick]] = counts.get(cats[pick], 0) + 1
        return [indices[i] for i in chosen]


def text_similarity(article_store, article_ids):
    """Frozen train-fitted TF-IDF cosine; unavailable-vector pairs are NaN."""
    lookup = [article_store.index.get(nid, 0) for nid in article_ids]
    vectors = article_store.text[lookup]
    matrix = (vectors @ vectors.T).toarray().astype(np.float32)
    valid = np.diff(vectors.indptr) > 0
    matrix[~(valid[:, None] & valid[None, :])] = np.nan
    return np.clip(matrix, 0, 1)


def diversity_stats(order, categories, similarity, prior_exposures, *, tail_threshold=10):
    if not order:
        return {"unique_categories": 0, "category_concentration": 0., "long_tail_share": 0.,
                "similarity_sum": 0., "similarity_pairs": 0}
    cats = [str(categories[i]) if categories[i] else "[unknown]" for i in order]
    counts = {cat: cats.count(cat) for cat in set(cats)}
    valid = np.asarray(similarity)[np.ix_(order, order)]
    triangle = valid[np.triu_indices(len(order), 1)]
    triangle = triangle[np.isfinite(triangle)]
    return {"unique_categories": len(counts), "category_concentration": max(counts.values())/len(order),
            "long_tail_share": sum(prior_exposures[i] <= tail_threshold for i in order)/len(order),
            "similarity_sum": float(triangle.sum()), "similarity_pairs": len(triangle)}


class FinalFeedService:
    """Compose frozen retrieval, Phase 5A features, primary ranking and re-ranking."""
    def __init__(self, retriever, feature_builder, ranker, reranker, article_store):
        self.retriever = retriever
        self.feature_builder = feature_builder
        self.ranker = ranker
        self.reranker = reranker
        self.article_store = article_store

    def recommend(self, history, timestamp, *, feed_size=10, candidate_count=500,
                  allocation=(70, 20, 10), preferred_categories=()):
        if candidate_count not in (100, 200, 500):
            raise ValueError("unsupported retrieval candidate count")
        candidates, diagnostics = self.retriever.recommend(history, candidate_count, allocation)
        ids = [row["article_id"] for row in candidates]
        if len(ids) != len(set(ids)) or set(ids) & set(history):
            raise ValueError("retrieval returned duplicate or historical article")
        features = self.feature_builder.build_candidates(history, ids, timestamp)
        scores = self.ranker.predict_scores(features)
        cats = [row["category"] for row in features]
        sim = text_similarity(self.article_store, ids)
        preferred = {str(value).casefold() for value in preferred_categories}
        if preferred and not history:
            prioritized = [i for i, cat in enumerate(cats) if str(cat).casefold() in preferred]
            others = [i for i in range(len(ids)) if i not in set(prioritized)]
            order = []
            for subset in (prioritized, others):
                if len(order) >= feed_size or not subset:
                    continue
                local = self.reranker.rerank([ids[i] for i in subset], scores[subset],
                    [cats[i] for i in subset], sim[np.ix_(subset, subset)], feed_size=feed_size)
                order.extend(subset[i] for i in local[:feed_size-len(order)])
        else:
            order = self.reranker.rerank(ids, scores, cats, sim, feed_size=feed_size)
        feed = [{**candidates[i], "rank_score": float(scores[i]), "feed_position": position}
                for position, i in enumerate(order, 1)]
        diagnostics.pop("quota_sets", None)
        return feed, diagnostics
