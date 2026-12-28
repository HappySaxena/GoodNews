"""All-original-test-impression logged ranking with frozen rankers."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from pulserank.lambdamart_ranker import LambdaMARTRanker
from pulserank.lightgbm_ranker import LightGBMRanker
from pulserank.pointwise_ranker import LogisticRanker, baseline_scores
from pulserank.ranking_eval import GroupAccumulator, calibration_bins, pointwise_metrics, rank_one_group
from pulserank.ranking_features import MODEL_FEATURES

ROOT = Path("data/processed/ranking/test")
OUT = Path("reports/final")


def main():
    if not (OUT / "frozen_configuration.json").exists():
        raise RuntimeError("final configuration was not frozen")
    schema = Path("data/processed/ranking/feature_schema.json")
    models = {"logistic": LogisticRanker.load(Path("artifacts/ranking/logistic"), schema_path=schema),
              "pointwise_lightgbm": LightGBMRanker.load(Path("artifacts/ranking/lightgbm"), schema),
              "lambdamart": LambdaMARTRanker.load(Path("artifacts/ranking/lambdamart"), schema)}
    names = ("historical_smoothed_ctr", "tfidf_text", "category_affinity", "weighted_content",
             "logistic", "pointwise_lightgbm", "lambdamart")
    acc = {name: GroupAccumulator() for name in names}
    features = pq.ParquetFile(ROOT / "features.parquet")
    groups = pq.ParquetFile(ROOT / "groups.parquet")
    if features.num_row_groups != groups.num_row_groups:
        raise ValueError("test ranking row-group boundary mismatch")
    labels_all, logistic_all, pointwise_all, ctr_all, lambda_all = [], [], [], [], []
    examples = []
    for rg in range(features.num_row_groups):
        frame = features.read_row_group(rg, columns=["impression_key", "position", "news_id", "label", *MODEL_FEATURES]).to_pandas()
        group = groups.read_row_group(rg, columns=["impression_key", "group_size", "positive_count"]).to_pandas()
        scores = baseline_scores(frame)
        scores["logistic"] = models["logistic"].predict_proba(frame)
        scores["pointwise_lightgbm"] = models["pointwise_lightgbm"].predict_proba(frame)
        scores["lambdamart"] = models["lambdamart"].predict_scores(frame)
        y = frame.label.to_numpy(dtype=np.int8)
        labels_all.append(y); logistic_all.append(scores["logistic"])
        pointwise_all.append(scores["pointwise_lightgbm"]); ctr_all.append(scores["historical_smoothed_ctr"])
        lambda_all.append(scores["lambdamart"].astype(np.float32))
        cursor = 0
        for row in group.itertuples(index=False):
            end = cursor + row.group_size
            if end > len(frame) or not (frame.impression_key.iloc[cursor:end] == row.impression_key).all() or int(y[cursor:end].sum()) != row.positive_count:
                raise ValueError("original test group or labels changed")
            ids = frame.news_id.iloc[cursor:end].tolist()
            results = {}
            for name in names:
                result = rank_one_group(ids, y[cursor:end], scores[name][cursor:end])
                acc[name].add(result); results[name] = result
            if len(examples) < 12 and results["lambdamart"]["ndcg_10"] == 0:
                examples.append({"impression_key": row.impression_key,
                                 "clicked_ids": [nid for nid, label in zip(ids, y[cursor:end]) if label],
                                 "lambdamart_top10": results["lambdamart"]["top_ids"][:10],
                                 "pointwise_top10": results["pointwise_lightgbm"]["top_ids"][:10]})
            cursor = end
        if cursor != len(frame):
            raise ValueError("orphan test candidate rows")
        if (rg+1) % 20 == 0:
            print(f"scored {rg+1}/{features.num_row_groups} test row groups", flush=True)
    y = np.concatenate(labels_all)
    logistic = np.concatenate(logistic_all)
    pointwise = np.concatenate(pointwise_all)
    ctr = np.concatenate(ctr_all)
    lambda_scores = np.concatenate(lambda_all)
    if len(y) != 2740998 or acc["lambdamart"].groups != 73152:
        raise ValueError("held-out logged test total differs")
    np.save(ROOT / "lambdamart_scores.npy", lambda_scores)
    rows = [{"model": name, **acc[name].finish()} for name in names]
    pd.DataFrame(rows).to_csv(OUT / "logged_ranking_metrics.csv", index=False)
    pointwise_rows = [{"model": name, **pointwise_metrics(y, probability)} for name, probability in
                      (("historical_smoothed_ctr", np.clip(ctr, 0, 1)), ("logistic", logistic), ("pointwise_lightgbm", pointwise))]
    pd.DataFrame(pointwise_rows).to_csv(OUT / "pointwise_probability_metrics.csv", index=False)
    for name, probability in (("logistic", logistic), ("pointwise_lightgbm", pointwise)):
        pd.DataFrame(calibration_bins(y, probability)).to_csv(OUT / f"{name}_calibration.csv", index=False)
    validation = pd.read_csv("reports/ranking/lambdamart_ranking_metrics.csv")
    comparison = pd.DataFrame(rows).merge(validation, on="model", suffixes=("_test", "_validation"))
    comparison["ndcg_10_change"] = comparison.ndcg_10_test-comparison.ndcg_10_validation
    comparison.to_csv(OUT / "ranking_validation_vs_test.csv", index=False)
    (OUT / "logged_failure_cases.json").write_text(json.dumps(examples, indent=2)+"\n", encoding="utf-8")
    summary = {"impressions": 73152, "candidates": len(y), "clicks": int(y.sum()),
               "ranking": rows, "probability": pointwise_rows, "frozen_config_used": True}
    (OUT / "logged_ranking_summary.json").write_text(json.dumps(summary, indent=2)+"\n", encoding="utf-8")
    print(json.dumps({"impressions": 73152, "clicks": int(y.sum()),
                      "lambdamart_ndcg_10": acc["lambdamart"].finish()["ndcg_10"]}, indent=2))


if __name__ == "__main__":
    main()
