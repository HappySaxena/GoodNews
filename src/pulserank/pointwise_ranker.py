"""Reusable streamed logistic pointwise ranker over Phase 5A features."""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy import sparse
from sklearn.linear_model import SGDClassifier
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from pulserank.ranking_features import MODEL_FEATURES

CATEGORICAL = ("category", "subcategory")
NUMERIC = tuple(name for name in MODEL_FEATURES if name not in CATEGORICAL)
ALPHAS = (1e-6, 1e-5, 1e-4)
SEED = 42


def numeric_array(frame: pd.DataFrame):
    values = frame.loc[:, NUMERIC].to_numpy(dtype=np.float32, na_value=np.nan)
    return np.nan_to_num(values, nan=0.0, posinf=0.0, neginf=0.0)


def categories_array(frame: pd.DataFrame):
    return frame.loc[:, CATEGORICAL].fillna("[unknown]").astype(str).to_numpy(dtype=object)


class RankingPreprocessor:
    def __init__(self, scaler=None, encoder=None):
        self.scaler = scaler or StandardScaler()
        self.encoder = encoder

    @classmethod
    def fit_training(cls, path: Path, batch_size=100_000):
        scaler = StandardScaler()
        categories = [set(), set()]
        for batch in pq.ParquetFile(path).iter_batches(batch_size=batch_size, columns=list(NUMERIC + CATEGORICAL)):
            frame = batch.to_pandas()
            scaler.partial_fit(numeric_array(frame))
            cat = categories_array(frame)
            for i in range(2):
                categories[i].update(cat[:, i].tolist())
        if not all(categories):
            raise ValueError("empty ranking training categories")
        ordered = [sorted(values) for values in categories]
        encoder = OneHotEncoder(categories=ordered, handle_unknown="ignore", sparse_output=True, dtype=np.float32)
        encoder.fit(np.array([[ordered[0][0], ordered[1][0]]], dtype=object))
        return cls(scaler, encoder)

    def transform(self, rows):
        frame = rows if isinstance(rows, pd.DataFrame) else pd.DataFrame(rows)
        missing = set(MODEL_FEATURES) - set(frame.columns)
        if missing:
            raise ValueError(f"missing ranking features: {sorted(missing)}")
        number = self.scaler.transform(numeric_array(frame)).astype(np.float32)
        category = self.encoder.transform(categories_array(frame))
        return sparse.hstack((sparse.csr_matrix(number), category), format="csr", dtype=np.float32)

    def transformed_feature_names(self):
        return list(NUMERIC) + self.encoder.get_feature_names_out(CATEGORICAL).tolist()


class LogisticRanker:
    def __init__(self, preprocessing: RankingPreprocessor, classifier: SGDClassifier,
                 *, schema_sha256: str = "", alpha: float | None = None):
        self.preprocessing = preprocessing
        self.classifier = classifier
        self.schema_sha256 = schema_sha256
        self.alpha = alpha

    def predict_proba(self, rows):
        matrix = self.preprocessing.transform(rows)
        return self.classifier.predict_proba(matrix)[:, 1]

    def save(self, path: Path):
        path.mkdir(parents=True, exist_ok=True)
        joblib.dump({"preprocessing": self.preprocessing, "classifier": self.classifier}, path / "ranker.joblib")
        metadata = {"version": "phase5b-v1", "schema_sha256": self.schema_sha256,
                    "alpha": self.alpha, "numeric_columns": list(NUMERIC),
                    "categorical_columns": list(CATEGORICAL),
                    "transformed_feature_names": self.preprocessing.transformed_feature_names(),
                    "objective": "unweighted logistic loss with L2 regularization, streamed SGD",
                    "model_input_features": list(MODEL_FEATURES)}
        (path / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
        return metadata

    @classmethod
    def load(cls, path: Path, *, schema_path: Path | None = None):
        metadata = json.loads((path / "metadata.json").read_text(encoding="utf-8"))
        if tuple(metadata["model_input_features"]) != MODEL_FEATURES or tuple(metadata["numeric_columns"]) != NUMERIC:
            raise ValueError("ranker feature schema differs from Phase 5A")
        if schema_path is not None:
            import hashlib
            if hashlib.sha256(schema_path.read_bytes()).hexdigest() != metadata["schema_sha256"]:
                raise ValueError("ranker preprocessing schema fingerprint differs")
        fitted = joblib.load(path / "ranker.joblib")
        ranker = cls(fitted["preprocessing"], fitted["classifier"],
                     schema_sha256=metadata["schema_sha256"], alpha=metadata["alpha"])
        if ranker.preprocessing.transformed_feature_names() != metadata["transformed_feature_names"]:
            raise ValueError("transformed feature order differs")
        return ranker


def new_classifier(alpha):
    return SGDClassifier(loss="log_loss", penalty="l2", alpha=alpha, class_weight=None,
                         random_state=SEED, shuffle=False, average=True,
                         learning_rate="constant", eta0=.01)


def baseline_scores(frame: pd.DataFrame):
    text = frame["tfidf_cosine"].to_numpy(dtype=np.float64)
    category = frame["category_affinity"].to_numpy(dtype=np.float64)
    subcategory = frame["subcategory_affinity"].to_numpy(dtype=np.float64)
    category_score = (category + subcategory) / 2
    return {"historical_smoothed_ctr": frame["smoothed_historical_ctr"].to_numpy(dtype=np.float64),
            "tfidf_text": text, "category_affinity": category_score,
            "weighted_content": .75 * text + .25 * category_score}
