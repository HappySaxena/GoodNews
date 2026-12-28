"""Sparse train-fitted article features and impression-local content retrieval."""
from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter_ns

import joblib
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import OneHotEncoder, normalize

from pulserank.popularity import KS, PopularityModel, load_artifact, load_eligible, load_titles

STRATEGIES = ("text", "category", "weighted")


def _clean(value):
    return value.strip() if isinstance(value, str) else ""


@dataclass
class ArticleFeatures:
    ids: list[str]
    titles: dict[str, str]
    categories: dict[str, str]
    subcategories: dict[str, str]
    missing_abstract: frozenset[str]
    text: sparse.csr_matrix
    category: sparse.csr_matrix
    vectorizer: TfidfVectorizer
    encoder: OneHotEncoder

    def __post_init__(self):
        self.index = {nid: i for i, nid in enumerate(self.ids)}
        self.text_nonzero = np.diff(self.text.indptr) > 0
        self.category_nonzero = np.diff(self.category.indptr) > 0

    @classmethod
    def fit(cls, news_path: Path, eligible: frozenset[str], *, max_features: int = 30_000):
        """Fit only on metadata for IDs observed in temporal train before cutoff."""
        table = pq.read_table(news_path, columns=["news_id", "title", "abstract", "category", "subcategory"])
        rows = {r["news_id"]: r for r in table.to_pylist() if r["news_id"] in eligible}
        if set(rows) != set(eligible):
            raise ValueError("eligible article metadata is missing")
        ids = sorted(rows)
        title = {nid: _clean(rows[nid]["title"]) for nid in ids}
        abstract = {nid: _clean(rows[nid]["abstract"]) for nid in ids}
        category = {nid: _clean(rows[nid]["category"]) or "[missing]" for nid in ids}
        subcategory = {nid: _clean(rows[nid]["subcategory"]) or "[missing]" for nid in ids}
        documents = [(title[nid] + " " + abstract[nid]).strip() for nid in ids]
        vectorizer = TfidfVectorizer(max_features=max_features, min_df=2, ngram_range=(1, 2),
                                     stop_words="english", strip_accents="unicode", dtype=np.float32)
        text = vectorizer.fit_transform(documents).tocsr()
        encoder = OneHotEncoder(handle_unknown="ignore", dtype=np.float32)
        category_data = [[category[nid], subcategory[nid]] for nid in ids]
        cat_matrix = encoder.fit_transform(category_data).tocsr()
        return cls(ids, title, category, subcategory,
                   frozenset(nid for nid in ids if not abstract[nid]), text, cat_matrix, vectorizer, encoder)

    def save(self, path: Path, *, train_end: str):
        path.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.vectorizer, path / "tfidf.joblib")
        joblib.dump(self.encoder, path / "category_encoder.joblib")
        sparse.save_npz(path / "article_text.npz", self.text)
        sparse.save_npz(path / "article_categories.npz", self.category)
        rows = [{"news_id": nid, "title": self.titles[nid], "category": self.categories[nid],
                 "subcategory": self.subcategories[nid], "missing_abstract": nid in self.missing_abstract}
                for nid in self.ids]
        pq.write_table(pa.Table.from_pylist(rows), path / "article_index.parquet", compression="zstd")
        (path / "metadata.json").write_text(json.dumps({"fit_scope": "train-known article metadata only",
                                                      "train_end": train_end, "articles": len(self.ids),
                                                      "vocabulary_size": len(self.vectorizer.vocabulary_),
                                                      "category_dimensions": self.category.shape[1],
                                                      "max_features": self.vectorizer.max_features}, indent=2) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path: Path):
        rows = pq.read_table(path / "article_index.parquet").to_pylist()
        ids = [r["news_id"] for r in rows]
        return cls(ids, {r["news_id"]: r["title"] for r in rows},
                   {r["news_id"]: r["category"] for r in rows},
                   {r["news_id"]: r["subcategory"] for r in rows},
                   frozenset(r["news_id"] for r in rows if r["missing_abstract"]),
                   sparse.load_npz(path / "article_text.npz").tocsr(),
                   sparse.load_npz(path / "article_categories.npz").tocsr(),
                   joblib.load(path / "tfidf.joblib"), joblib.load(path / "category_encoder.joblib"))


class ContentModel:
    def __init__(self, features: ArticleFeatures, fallback: PopularityModel,
                 strategy: str = "weighted", weight: float = 0.5, batch_size: int = 32):
        if strategy not in STRATEGIES:
            raise ValueError("unknown content strategy")
        if not 0 <= weight <= 1:
            raise ValueError("weight must be between 0 and 1")
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        if set(features.ids) != set(fallback.eligible):
            raise ValueError("content and popularity catalogues differ")
        self.features, self.fallback = features, fallback
        self.strategy, self.weight, self.batch_size = strategy, weight, batch_size
        self.eligible = fallback.eligible
        self._ids = np.asarray(features.ids)

    def _indices(self, history):
        return [self.features.index[nid] for nid in history if nid in self.features.index]

    def is_fallback(self, history) -> bool:
        indices = self._indices(history)
        if not indices:
            return True
        has_text = bool(self.features.text_nonzero[indices].any())
        has_cat = bool(self.features.category_nonzero[indices].any())
        if self.strategy == "text":
            return not has_text
        if self.strategy == "category":
            return not has_cat
        return not (has_text or has_cat)

    def _scores(self, histories):
        text_rows, cat_rows = [], []
        for history in histories:
            indices = self._indices(history)
            if indices:
                text_rows.append(sparse.csr_matrix(self.features.text[indices].sum(axis=0) / len(indices)))
                cat_rows.append(sparse.csr_matrix(self.features.category[indices].sum(axis=0) / len(indices)))
            else:
                text_rows.append(sparse.csr_matrix((1, self.features.text.shape[1]), dtype=np.float32))
                cat_rows.append(sparse.csr_matrix((1, self.features.category.shape[1]), dtype=np.float32))
        text_profiles = normalize(sparse.vstack(text_rows).tocsr(), norm="l2", copy=False)
        cat_profiles = sparse.vstack(cat_rows).tocsr()
        text_scores = (text_profiles @ self.features.text.T).toarray().astype(np.float32)
        cat_scores = ((cat_profiles @ self.features.category.T) / 2).toarray().astype(np.float32)
        return text_scores, cat_scores

    @staticmethod
    def _top_indices(scores: np.ndarray, limit: int) -> np.ndarray:
        """Exact score-descending, ID-ascending top-K, including boundary ties."""
        limit = min(limit, len(scores))
        if limit == len(scores):
            chosen = np.arange(len(scores))
        else:
            candidate = np.argpartition(-scores, limit - 1)[:limit]
            threshold = scores[candidate].min()
            high = np.flatnonzero(scores > threshold)
            equal = np.flatnonzero(scores == threshold)
            chosen = np.concatenate((high, equal[:limit - len(high)]))
        return chosen[np.lexsort((chosen, -scores[chosen]))]

    def _recommend_block(self, histories, k, *, details=False):
        text_scores, cat_scores = self._scores(histories)
        outputs = []
        for row, history in enumerate(histories):
            if self.is_fallback(history):
                ids = self.fallback.recommend_ids(history, k)
                if details:
                    outputs.append([{"article_id": nid, "title": self.features.titles[nid],
                                     "score": self.fallback.score(nid), "text_similarity": 0.0,
                                     "category_affinity": 0.0, "fallback": True} for nid in ids])
                else:
                    outputs.append(ids)
                continue
            if self.strategy == "text":
                scores = text_scores[row]
            elif self.strategy == "category":
                scores = cat_scores[row]
            else:
                scores = self.weight * text_scores[row] + (1 - self.weight) * cat_scores[row]
            excluded = set(history)
            order = self._top_indices(scores, k + len(excluded))
            indices = [i for i in order if self.features.ids[i] not in excluded][:k]
            if details:
                outputs.append([{"article_id": self.features.ids[i], "title": self.features.titles[self.features.ids[i]],
                                 "score": float(scores[i]), "text_similarity": float(text_scores[row, i]),
                                 "category_affinity": float(cat_scores[row, i]), "fallback": False}
                                for i in indices])
            else:
                outputs.append([self.features.ids[i] for i in indices])
        return outputs

    def _rank_row(self, history, text_scores, cat_scores, k):
        if self.is_fallback(history):
            return self.fallback.recommend_ids(history, k)
        if self.strategy == "text":
            scores = text_scores
        elif self.strategy == "category":
            scores = cat_scores
        else:
            scores = self.weight * text_scores + (1 - self.weight) * cat_scores
        excluded = set(history)
        order = self._top_indices(scores, k + len(excluded))
        return [self.features.ids[i] for i in order if self.features.ids[i] not in excluded][:k]

    def recommend_many_batch(self, histories, k, models: dict):
        """Share sparse profile scoring across content strategies and weights."""
        output = {name: ([], []) for name in models}
        for offset in range(0, len(histories), self.batch_size):
            block = histories[offset:offset + self.batch_size]
            start = perf_counter_ns()
            text_scores, cat_scores = self._scores(block)
            shared_ms = (perf_counter_ns() - start) / 1_000_000 / len(block) / len(models)
            for name, model in models.items():
                if model.features is not self.features or model.fallback is not self.fallback:
                    raise ValueError("models must share fitted article features and fallback")
                start = perf_counter_ns()
                ranked = [model._rank_row(history, text_scores[i], cat_scores[i], k)
                          for i, history in enumerate(block)]
                per_query_ms = shared_ms + (perf_counter_ns() - start) / 1_000_000 / len(block)
                output[name][0].extend(ranked)
                output[name][1].extend([per_query_ms] * len(block))
        return output

    def recommend_batch(self, histories, k):
        results, latencies = [], []
        for offset in range(0, len(histories), self.batch_size):
            block = histories[offset:offset + self.batch_size]
            start = perf_counter_ns()
            outputs = self._recommend_block(block, k)
            per_query_ms = (perf_counter_ns() - start) / 1_000_000 / len(block)
            results.extend(outputs)
            latencies.extend([per_query_ms] * len(block))
        return results, latencies

    def recommend_ids(self, history, k):
        return self.recommend_batch([history], k)[0][0]

    def recommend(self, history, k):
        return self._recommend_block([history], k, details=True)[0]


def main():
    parser = argparse.ArgumentParser(description="Return top-K content recommendations")
    parser.add_argument("--artifact", type=Path, default=Path("artifacts/content"))
    parser.add_argument("--popularity-artifact", type=Path, default=Path("artifacts/popularity"))
    parser.add_argument("--processed", type=Path, default=Path("data/processed"))
    parser.add_argument("--strategy", choices=STRATEGIES, default="weighted")
    parser.add_argument("--weight", type=float, default=None)
    parser.add_argument("--k", type=int, choices=KS, default=10)
    parser.add_argument("--history", nargs="*", default=[])
    args = parser.parse_args()
    selection = json.loads(Path("reports/content/selection.json").read_text(encoding="utf-8"))
    pop_selection = json.loads(Path("reports/baselines/selection.json").read_text(encoding="utf-8"))
    counts, global_ctr = load_artifact(args.popularity_artifact)
    eligible = load_eligible(args.processed / "temporal/article_eligibility.parquet")
    fallback = PopularityModel(pop_selection["selected_strategy"], counts, global_ctr, eligible,
                               load_titles(args.processed / "train/news.parquet"), pop_selection["selected_alpha"])
    model = ContentModel(ArticleFeatures.load(args.artifact), fallback, args.strategy,
                         selection["selected_weight"] if args.weight is None else args.weight)
    print(json.dumps(model.recommend(args.history, args.k), indent=2))


if __name__ == "__main__":
    main()
