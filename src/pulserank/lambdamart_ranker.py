"""Reusable LambdaMART scorer over the Phase 5A feature schema."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np

from pulserank.lightgbm_ranker import FEATURE_NAMES, LightGBMRanker
from pulserank.ranking_features import MODEL_FEATURES


class LambdaMARTRanker(LightGBMRanker):
    def predict_scores(self, rows):
        return np.asarray(self.model.predict(self.transform(rows), num_threads=4), dtype=np.float64)

    def predict_proba(self, rows):
        raise TypeError("LambdaMART scores are not click probabilities")

    def save(self, path: Path, configuration: dict):
        path.mkdir(parents=True, exist_ok=True)
        self.model.save_model(str(path / "model.txt"))
        meta = {"version": "phase5d-v1", "schema_sha256": self.schema_sha256,
                "model_input_features": list(MODEL_FEATURES), "feature_names": FEATURE_NAMES,
                "categorical_vocabulary": self.categories, "configuration": configuration,
                "best_iteration": self.model.best_iteration, "output": "uncalibrated ranking score"}
        (path / "feature_schema.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
        return meta

    @classmethod
    def load(cls, path: Path, schema_path: Path | None = None):
        meta = json.loads((path / "feature_schema.json").read_text(encoding="utf-8"))
        if meta["model_input_features"] != list(MODEL_FEATURES) or meta["feature_names"] != FEATURE_NAMES:
            raise ValueError("LambdaMART feature schema differs")
        if schema_path and hashlib.sha256(schema_path.read_bytes()).hexdigest() != meta["schema_sha256"]:
            raise ValueError("Phase 5A schema fingerprint differs")
        return cls(lgb.Booster(model_file=str(path / "model.txt")), meta["categorical_vocabulary"], meta["schema_sha256"])
