"""Phase 5A point-in-time features for logged, exposed impression candidates."""
from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from scipy import sparse
from sklearn.preprocessing import normalize

from pulserank.content import ArticleFeatures

INITIAL_CTR_PRIOR = 0.04  # predetermined, not estimated from future training or validation rows
SMOOTHING_ALPHA = 100.0
MODEL_FEATURES = (
    "tfidf_cosine", "category_affinity", "subcategory_affinity", "history_length",
    "unique_history_categories", "history_contains_candidate", "prior_exposures", "prior_clicks",
    "smoothed_historical_ctr", "log1p_prior_exposures", "log1p_prior_clicks",
    "title_length", "abstract_length", "missing_abstract", "category", "subcategory",
    "hour_of_day", "hours_since_first_observed", "missing_first_observation", "missing_article_metadata",
)
ID_COLUMNS = ("partition", "impression_key", "position", "news_id", "timestamp", "label")
FEATURE_SCHEMA = pa.schema([
    ("partition", pa.string()), ("impression_key", pa.string()), ("position", pa.int32()),
    ("news_id", pa.string()), ("timestamp", pa.timestamp("us")), ("label", pa.int8()),
    ("tfidf_cosine", pa.float32()), ("category_affinity", pa.float32()),
    ("subcategory_affinity", pa.float32()), ("history_length", pa.int32()),
    ("unique_history_categories", pa.int16()), ("history_contains_candidate", pa.bool_()),
    ("prior_exposures", pa.int32()), ("prior_clicks", pa.int32()),
    ("smoothed_historical_ctr", pa.float32()), ("log1p_prior_exposures", pa.float32()),
    ("log1p_prior_clicks", pa.float32()), ("title_length", pa.int32()),
    ("abstract_length", pa.int32()), ("missing_abstract", pa.bool_()),
    ("category", pa.string()), ("subcategory", pa.string()), ("hour_of_day", pa.int8()),
    ("hours_since_first_observed", pa.float32()), ("missing_first_observation", pa.bool_()),
    ("missing_article_metadata", pa.bool_()),
])
GROUP_SCHEMA = pa.schema([
    ("partition", pa.string()), ("impression_key", pa.string()),
    ("timestamp", pa.timestamp("us")), ("group_size", pa.int32()), ("positive_count", pa.int32()),
])
STATS_SCHEMA = pa.schema([
    ("news_id", pa.string()), ("exposures", pa.int64()), ("clicks", pa.int64()),
    ("first_observed_at", pa.timestamp("us")),
])


def _clean(value):
    return value.strip() if isinstance(value, str) else ""


@dataclass(frozen=True)
class ArticleInfo:
    title: str = ""
    abstract: str = ""
    category: str = "[unknown]"
    subcategory: str = "[unknown]"
    missing_metadata: bool = True

    @classmethod
    def from_row(cls, row):
        return cls(_clean(row.get("title")), _clean(row.get("abstract")),
                   _clean(row.get("category")) or "[unknown]",
                   _clean(row.get("subcategory")) or "[unknown]", False)


class ArticleStore:
    """Frozen train-fitted text/category transforms plus metadata for new train-news IDs."""
    def __init__(self, features: ArticleFeatures, news_rows: list[dict]):
        self.vectorizer, self.encoder = features.vectorizer, features.encoder
        self.info = {row["news_id"]: ArticleInfo.from_row(row) for row in news_rows}
        if set(features.ids) - set(self.info):
            raise ValueError("fitted content article metadata is missing")
        extra = sorted(set(self.info) - set(features.ids))
        documents = [(self.info[nid].title + " " + self.info[nid].abstract).strip() for nid in extra]
        extra_text = self.vectorizer.transform(documents).astype(np.float32) if extra else sparse.csr_matrix((0, features.text.shape[1]), dtype=np.float32)
        categories = [[self.info[nid].category, self.info[nid].subcategory] for nid in extra]
        extra_category = self.encoder.transform(categories).astype(np.float32) if extra else sparse.csr_matrix((0, features.category.shape[1]), dtype=np.float32)
        self.ids = list(features.ids) + extra
        self.index = {nid: i + 1 for i, nid in enumerate(self.ids)}
        self.text = sparse.vstack([sparse.csr_matrix((1, features.text.shape[1]), dtype=np.float32),
                                   features.text, extra_text], format="csr")
        self.category_matrix = sparse.vstack([sparse.csr_matrix((1, features.category.shape[1]), dtype=np.float32),
                                              features.category, extra_category], format="csr")
        self.train_fitted_article_count = len(features.ids)
        self.transformed_new_article_count = len(extra)

    @classmethod
    def load(cls, content_root: Path, news_path: Path):
        rows = pq.read_table(news_path, columns=["news_id", "title", "abstract", "category", "subcategory"]).to_pylist()
        return cls(ArticleFeatures.load(content_root), rows)

    def metadata(self, nid: str, overrides=None) -> ArticleInfo:
        if overrides and nid in overrides:
            return ArticleInfo.from_row(overrides[nid])
        return self.info.get(nid, ArticleInfo())

    def _text_row(self, nid: str, overrides=None):
        if overrides and nid in overrides:
            info = self.metadata(nid, overrides)
            return self.vectorizer.transform([(info.title + " " + info.abstract).strip()]).astype(np.float32)
        return self.text[self.index.get(nid, 0)]

    def profile(self, history: list[str], overrides=None):
        known = [self.index[nid] for nid in history if nid in self.index and not (overrides and nid in overrides)]
        vectors = self.text[known] if known else sparse.csr_matrix((0, self.text.shape[1]), dtype=np.float32)
        if overrides:
            custom = [self._text_row(nid, overrides) for nid in history if nid in overrides]
            if custom:
                vectors = sparse.vstack([vectors, *custom], format="csr")
        if vectors.shape[0] == 0:
            return sparse.csr_matrix((1, self.text.shape[1]), dtype=np.float32)
        return normalize(sparse.csr_matrix(vectors.sum(axis=0)), norm="l2")

    def similarities(self, history: list[str], candidate_ids: list[str], overrides=None):
        profile = self.profile(history, overrides)
        if not profile.nnz:
            return np.zeros(len(candidate_ids), dtype=np.float32)
        if overrides and any(nid in overrides for nid in candidate_ids):
            rows = sparse.vstack([self._text_row(nid, overrides) for nid in candidate_ids], format="csr")
        else:
            rows = self.text[[self.index.get(nid, 0) for nid in candidate_ids]]
        return np.asarray((rows @ profile.T).toarray()).ravel().astype(np.float32)


@dataclass
class HistoricalState:
    exposures: Counter = field(default_factory=Counter)
    clicks: Counter = field(default_factory=Counter)
    first_observed: dict[str, datetime] = field(default_factory=dict)
    total_exposures: int = 0
    total_clicks: int = 0

    def prior_ctr(self):
        return self.total_clicks / self.total_exposures if self.total_exposures else INITIAL_CTR_PRIOR

    def observe_timestamp_group(self, impressions: list[dict]):
        """Commit one complete timestamp group only after all its feature rows are built."""
        if not impressions:
            return
        stamp = impressions[0]["timestamp"]
        if any(row["timestamp"] != stamp for row in impressions):
            raise ValueError("mixed timestamps in feedback group")
        for row in impressions:
            for nid in (*row["history"], *row["candidate_ids"]):
                self.first_observed.setdefault(nid, stamp)
            for nid, label in zip(row["candidate_ids"], row["labels"]):
                self.exposures[nid] += 1
                self.clicks[nid] += label
                self.total_exposures += 1
                self.total_clicks += label

    def save(self, path: Path, train_end: datetime):
        path.mkdir(parents=True, exist_ok=True)
        ids = sorted(set(self.exposures) | set(self.first_observed))
        with pq.ParquetWriter(path / "train_cutoff_stats.parquet", STATS_SCHEMA, compression="zstd") as writer:
            for start in range(0, len(ids), 10_000):
                rows = [{"news_id": nid, "exposures": self.exposures[nid], "clicks": self.clicks[nid],
                         "first_observed_at": self.first_observed.get(nid)} for nid in ids[start:start + 10_000]]
                writer.write_table(pa.Table.from_pylist(rows, schema=STATS_SCHEMA))
        meta = {"train_end": train_end.isoformat(), "initial_ctr_prior": INITIAL_CTR_PRIOR,
                "smoothing_alpha": SMOOTHING_ALPHA, "total_exposures": self.total_exposures,
                "total_clicks": self.total_clicks, "articles_with_observation": len(ids),
                "scope": "temporal train only; exact timestamp ties committed together"}
        (path / "metadata.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
        return meta

    @classmethod
    def load(cls, path: Path):
        table = pq.read_table(path / "train_cutoff_stats.parquet").to_pylist()
        meta = json.loads((path / "metadata.json").read_text(encoding="utf-8"))
        if meta["initial_ctr_prior"] != INITIAL_CTR_PRIOR or meta["smoothing_alpha"] != SMOOTHING_ALPHA:
            raise ValueError("ranking prior configuration differs")
        state = cls(Counter({r["news_id"]: r["exposures"] for r in table}),
                    Counter({r["news_id"]: r["clicks"] for r in table}),
                    {r["news_id"]: r["first_observed_at"] for r in table if r["first_observed_at"] is not None},
                    meta["total_exposures"], meta["total_clicks"])
        return state


class RankingFeatureBuilder:
    def __init__(self, articles: ArticleStore, state: HistoricalState):
        self.articles, self.state = articles, state

    def build_candidates(self, history: list[str], candidate_ids: list[str], timestamp: datetime,
                         *, metadata_overrides=None) -> list[dict]:
        """Serve a new candidate group using a supplied frozen or point-in-time state."""
        history = history or []
        history_set = set(history)
        hist_info = [self.articles.metadata(nid, metadata_overrides) for nid in history]
        known_history = [info for info in hist_info if not info.missing_metadata]
        categories = Counter(info.category for info in known_history)
        subcategories = Counter(info.subcategory for info in known_history)
        denom = len(known_history)
        similarities = self.articles.similarities(history, candidate_ids, metadata_overrides)
        prior = self.state.prior_ctr()
        rows = []
        for nid, similarity in zip(candidate_ids, similarities):
            info = self.articles.metadata(nid, metadata_overrides)
            exposure = self.state.exposures[nid]
            click = self.state.clicks[nid]
            first = self.state.first_observed.get(nid)
            age = (timestamp - first).total_seconds() / 3600 if first is not None and first < timestamp else None
            rows.append({"tfidf_cosine": float(similarity),
                         "category_affinity": categories[info.category] / denom if denom and not info.missing_metadata else 0.0,
                         "subcategory_affinity": subcategories[info.subcategory] / denom if denom and not info.missing_metadata else 0.0,
                         "history_length": len(history), "unique_history_categories": len(categories),
                         "history_contains_candidate": nid in history_set,
                         "prior_exposures": exposure, "prior_clicks": click,
                         "smoothed_historical_ctr": (click + SMOOTHING_ALPHA * prior) / (exposure + SMOOTHING_ALPHA),
                         "log1p_prior_exposures": math.log1p(exposure), "log1p_prior_clicks": math.log1p(click),
                         "title_length": len(info.title.split()), "abstract_length": len(info.abstract.split()),
                         "missing_abstract": not bool(info.abstract), "category": info.category,
                         "subcategory": info.subcategory, "hour_of_day": timestamp.hour,
                         "hours_since_first_observed": age, "missing_first_observation": age is None,
                         "missing_article_metadata": info.missing_metadata})
        return rows


def feature_schema_document():
    return {"version": "phase5a-v1", "id_columns": list(ID_COLUMNS),
            "model_features_ordered": list(MODEL_FEATURES),
            "parquet_schema": [{"name": field.name, "type": str(field.type), "nullable": field.nullable} for field in FEATURE_SCHEMA],
            "categorical_features": ["category", "subcategory"],
            "never_model_inputs": ["partition", "impression_key", "position", "news_id", "timestamp", "label", "user_id"],
            "initial_ctr_prior": INITIAL_CTR_PRIOR, "smoothing_alpha": SMOOTHING_ALPHA,
            "missing_defaults": {"unknown_article_text_similarity": 0, "unknown_category_affinity": 0,
                                 "unknown_article_counts": 0, "missing_title_length": 0,
                                 "missing_abstract_length": 0, "missing_abstract_flag": True,
                                 "unknown_category": "[unknown]", "unknown_subcategory": "[unknown]",
                                 "missing_first_observation": True, "hours_since_first_observed": None},
            "time_unit": "hours from first prior observation, not publication",
            "length_unit": "whitespace-separated words",
            "text_rule": "L2-normalized sum of frozen TF-IDF vectors for known original history articles, cosine with candidate",
            "affinity_rule": "fraction of history articles with known metadata matching candidate category or subcategory; zero when denominator or candidate metadata is missing",
            "ctr_prior_rule": "cumulative CTR from strictly earlier training timestamp groups; fixed 0.04 until first prior exposure",
            "history_rule": "original impression-local pre-impression click sequence; unavailable exact click times are not reconstructed"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--processed", type=Path, default=Path("data/processed"))
    parser.add_argument("--content-artifacts", type=Path, default=Path("artifacts/content"))
    parser.add_argument("--output", type=Path, default=Path("data/processed/ranking"))
    args = parser.parse_args()
    from pulserank.prepare_ranking import prepare
    print(json.dumps(prepare(args.processed, args.content_artifacts, args.output), indent=2))


if __name__ == "__main__":
    main()
