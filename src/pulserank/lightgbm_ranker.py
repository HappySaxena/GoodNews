"""Train-fitted native categorical preprocessing and reusable LightGBM scoring."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from pulserank.pointwise_ranker import CATEGORICAL, NUMERIC
from pulserank.ranking_features import MODEL_FEATURES

FEATURE_NAMES = list(NUMERIC + CATEGORICAL)


class LightGBMRanker:
    def __init__(self, model=None, categories=None, schema_sha256=""):
        self.model = model
        self.categories = categories or {name: [] for name in CATEGORICAL}
        self.schema_sha256 = schema_sha256

    def transform(self, rows):
        frame = rows if isinstance(rows, pd.DataFrame) else pd.DataFrame(rows)
        missing = set(MODEL_FEATURES) - set(frame.columns)
        if missing:
            raise ValueError(f"missing ranking features: {sorted(missing)}")
        output = np.empty((len(frame), len(FEATURE_NAMES)), dtype=np.float32)
        for i, name in enumerate(NUMERIC):
            output[:, i] = pd.to_numeric(frame[name], errors="coerce").to_numpy(dtype=np.float32, na_value=np.nan)
        output[:, :len(NUMERIC)][~np.isfinite(output[:, :len(NUMERIC)])] = np.nan
        for i, name in enumerate(CATEGORICAL, len(NUMERIC)):
            values = frame[name].fillna("[unknown]").astype(str)
            codes = pd.Categorical(values, categories=self.categories[name]).codes
            output[:, i] = codes.astype(np.float32)
            output[codes < 0, i] = np.nan
        return output

    def predict_proba(self, rows):
        return np.asarray(self.model.predict(self.transform(rows), num_threads=4), dtype=np.float64)

    def save(self, path: Path):
        path.mkdir(parents=True, exist_ok=True)
        self.model.save_model(str(path / "model.txt"))
        meta = {"version": "phase5c-v1", "schema_sha256": self.schema_sha256,
                "model_input_features": list(MODEL_FEATURES), "feature_names": FEATURE_NAMES,
                "categorical_vocabulary": self.categories,
                "best_iteration": self.model.best_iteration}
        (path / "feature_schema.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
        return meta

    @classmethod
    def load(cls, path: Path, schema_path: Path | None = None):
        meta = json.loads((path / "feature_schema.json").read_text(encoding="utf-8"))
        if meta["model_input_features"] != list(MODEL_FEATURES) or meta["feature_names"] != FEATURE_NAMES:
            raise ValueError("LightGBM feature schema differs")
        if schema_path and hashlib.sha256(schema_path.read_bytes()).hexdigest() != meta["schema_sha256"]:
            raise ValueError("Phase 5A schema fingerprint differs")
        return cls(lgb.Booster(model_file=str(path / "model.txt")), meta["categorical_vocabulary"], meta["schema_sha256"])
