"""Phase 5C pointwise LightGBM training and logged-impression validation."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from time import perf_counter

import lightgbm as lgb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from pulserank.lightgbm_ranker import FEATURE_NAMES, LightGBMRanker
from pulserank.pointwise_ranker import CATEGORICAL, NUMERIC, baseline_scores
from pulserank.ranking_eval import GroupAccumulator, calibration_bins, pointwise_metrics, rank_one_group
from pulserank.ranking_features import MODEL_FEATURES

PROCESSED = Path("data/processed/ranking")
REPORT = Path("reports/ranking")
ARTIFACT = Path("artifacts/ranking/lightgbm")


def load_data(path):
    return pq.read_table(path, columns=["impression_key", "position", "news_id", "label", *MODEL_FEATURES]).to_pandas()


def group_bounds(groups, frame):
    sizes = groups.group_size.to_numpy(dtype=np.int64)
    starts = np.r_[0, np.cumsum(sizes)[:-1]]
    ends = starts + sizes
    if ends[-1] != len(frame) or not np.array_equal(frame.impression_key.iloc[starts].to_numpy(), groups.impression_key.to_numpy()):
        raise ValueError("Phase 5A impression groups changed")
    if not np.array_equal(np.add.reduceat(frame.label.to_numpy(dtype=np.int8), starts), groups.positive_count.to_numpy()):
        raise ValueError("Phase 5A click labels changed")
    return starts, ends


def ranking_metrics(frame, groups, score, *, detailed=False):
    starts, ends = group_bounds(groups, frame)
    accumulator = GroupAccumulator()
    segments = {key: GroupAccumulator() for key in ("0", "1-5", "6-20", "21+")}
    examples = []
    ids = frame.news_id.to_numpy()
    labels = frame.label.to_numpy(dtype=np.int8)
    histories = frame.history_length.to_numpy()
    for start, end in zip(starts, ends):
        result = rank_one_group(ids[start:end].tolist(), labels[start:end], score[start:end])
        accumulator.add(result)
        if detailed:
            length = histories[start]
            bucket = "0" if length == 0 else "1-5" if length <= 5 else "6-20" if length <= 20 else "21+"
            segments[bucket].add(result)
            if len(examples) < 8 and result["ndcg_10"] == 0 and result["positives"]:
                examples.append({"impression_key": frame.impression_key.iloc[start], "history_length": int(length),
                                 "clicked_ids": ids[start:end][labels[start:end] == 1].tolist(),
                                 "top10_ids": result["top_ids"][:10], "candidate_count": int(end-start)})
    return accumulator.finish(), ({k: v.finish() for k, v in segments.items()} if detailed else None), examples


def main():
    REPORT.mkdir(parents=True, exist_ok=True)
    schema_path = PROCESSED / "feature_schema.json"
    schema = json.loads(schema_path.read_text(encoding="utf-8"))
    if tuple(schema["model_features_ordered"]) != MODEL_FEATURES:
        raise ValueError("Phase 5A feature order changed")
    start_time = perf_counter()
    train = load_data(PROCESSED / "train/features.parquet")
    valid = load_data(PROCESSED / "validation/features.parquet")
    groups = pq.read_table(PROCESSED / "validation/groups.parquet").to_pandas()
    group_bounds(groups, valid)
    categories = {name: sorted(train[name].fillna("[unknown]").astype(str).unique().tolist()) for name in CATEGORICAL}
    ranker = LightGBMRanker(categories=categories, schema_sha256=hashlib.sha256(schema_path.read_bytes()).hexdigest())
    xtrain, ytrain = ranker.transform(train), train.label.to_numpy(dtype=np.int8)
    xvalid, yvalid = ranker.transform(valid), valid.label.to_numpy(dtype=np.int8)
    train_set = lgb.Dataset(xtrain, label=ytrain, feature_name=FEATURE_NAMES, categorical_feature=list(CATEGORICAL), free_raw_data=True)
    valid_set = lgb.Dataset(xvalid, label=yvalid, reference=train_set, free_raw_data=True)
    del xtrain
    configs = [dict(learning_rate=.05, num_leaves=31, n_estimators=300),
               dict(learning_rate=.05, num_leaves=15, n_estimators=300)]
    tuning = []
    candidates = []
    for config in configs:
        begin = perf_counter()
        params = {"objective": "binary", "metric": "binary_logloss", "learning_rate": config["learning_rate"],
                  "num_leaves": config["num_leaves"], "verbosity": -1, "num_threads": 4,
                  "max_bin": 127, "feature_fraction": 1.0, "seed": 42, "deterministic": True,
                  "force_col_wise": True}
        model = lgb.train(params, train_set, num_boost_round=config["n_estimators"], valid_sets=[valid_set],
                          callbacks=[lgb.early_stopping(25, verbose=False)])
        predictions = model.predict(xvalid, num_threads=4)
        ranking, _, _ = ranking_metrics(valid, groups, predictions)
        row = {**config, "best_iteration": model.best_iteration, "train_seconds": perf_counter()-begin,
               "validation_ndcg_10": ranking["ndcg_10"], "validation_log_loss": pointwise_metrics(yvalid, predictions)["log_loss"]}
        print(json.dumps(row), flush=True)
        tuning.append(row)
        candidates.append(model)
    choice = max(range(len(tuning)), key=lambda i: (tuning[i]["validation_ndcg_10"], -tuning[i]["validation_log_loss"]))
    ranker.model = candidates[choice]
    artifact_meta = ranker.save(ARTIFACT)
    loaded = LightGBMRanker.load(ARTIFACT, schema_path)
    sample = valid.iloc[:500]
    consistency_error = float(np.max(np.abs(ranker.predict_proba(sample)-loaded.predict_proba(sample))))
    if consistency_error > 1e-7:
        raise ValueError("loaded model prediction mismatch")
    latency = {}
    for count in (100, 500):
        subset = valid.iloc[:count]
        durations = []
        for _ in range(30):
            tick = perf_counter(); loaded.predict_proba(subset); durations.append((perf_counter()-tick)*1000)
        latency[str(count)] = {"median_ms": float(np.median(durations)), "p95_ms": float(np.percentile(durations, 95))}
    predictions = loaded.predict_proba(valid)
    np.save(REPORT / "lightgbm_validation_probabilities.npy", predictions.astype(np.float32))
    scores = {"lightgbm": predictions, **baseline_scores(valid)}
    logistic_path = REPORT / "validation_predictions.parquet"
    if logistic_path.exists():
        logistic = pq.read_table(logistic_path, columns=["logistic_probability"]).column(0).to_numpy()
        if len(logistic) == len(valid):
            scores["logistic"] = logistic
    ranking_rows = []
    segments = examples = None
    for name, values in scores.items():
        metrics, segment, failure = ranking_metrics(valid, groups, values, detailed=name == "lightgbm")
        ranking_rows.append({"model": name, **metrics})
        if name == "lightgbm":
            segments, examples = segment, failure
    pointwise = pointwise_metrics(yvalid, predictions)
    bins = calibration_bins(yvalid, predictions)
    pd.DataFrame(ranking_rows).to_csv(REPORT / "lightgbm_ranking_metrics.csv", index=False)
    pd.DataFrame(bins).to_csv(REPORT / "lightgbm_calibration.csv", index=False)
    pd.DataFrame(tuning).to_csv(REPORT / "lightgbm_tuning.csv", index=False)
    importance = pd.DataFrame({"feature": FEATURE_NAMES,
                               "gain": loaded.model.feature_importance(importance_type="gain"),
                               "split": loaded.model.feature_importance(importance_type="split")})
    importance.to_csv(REPORT / "lightgbm_feature_importance.csv", index=False)
    for kind in ("gain", "split"):
        top = importance.nlargest(15, kind).sort_values(kind)
        fig, ax = plt.subplots(figsize=(8, 6)); ax.barh(top.feature, top[kind]); ax.set(title=f"LightGBM {kind} importance", xlabel=kind)
        fig.tight_layout(); fig.savefig(REPORT / f"lightgbm_importance_{kind}.png", dpi=140); plt.close(fig)
    fig, ax = plt.subplots(figsize=(6, 5))
    used = [b for b in bins if b["count"]]
    ax.plot([0, 1], [0, 1], "--", color="gray")
    ax.plot([b["mean_prediction"] for b in used], [b["observed_ctr"] for b in used], "o-")
    ax.set(xlabel="Predicted probability", ylabel="Observed click rate", title="LightGBM calibration")
    fig.tight_layout(); fig.savefig(REPORT / "lightgbm_calibration.png", dpi=140); plt.close(fig)
    ranking_table = pd.DataFrame(ranking_rows)
    fig, ax = plt.subplots(figsize=(8, 4)); ax.barh(ranking_table.model, ranking_table.ndcg_10)
    ax.set(xlabel="NDCG@10", title="Original logged validation impressions")
    fig.tight_layout(); fig.savefig(REPORT / "lightgbm_ranking_comparison.png", dpi=140); plt.close(fig)
    selected = ranking_rows[0]
    comparisons = {row["model"]: {metric: {"absolute": selected[metric]-row[metric],
                                  "relative_pct": 100*(selected[metric]/row[metric]-1) if row[metric] else None}
                                  for metric in ("mrr", "ndcg_5", "ndcg_10", "group_auc", "precision_5", "precision_10")}
                   for row in ranking_rows[1:]}
    output = {"training_rows": len(train), "training_clicks": int(ytrain.sum()),
              "validation_rows": len(valid), "validation_clicks": int(yvalid.sum()), "validation_groups": len(groups),
              "selection_metric": "validation NDCG@10", "selected_configuration": tuning[choice],
              "tuning": tuning, "pointwise": pointwise, "ranking": ranking_rows,
              "comparisons": comparisons, "history_segments": segments, "failure_cases": examples,
              "latency": latency, "loading_max_probability_difference": consistency_error,
              "artifact": artifact_meta, "total_seconds": perf_counter()-start_time,
              "reserved_test_evaluated": False}
    (REPORT / "lightgbm_summary.json").write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"selected": tuning[choice], "pointwise": pointwise, "latency": latency}, indent=2))


if __name__ == "__main__":
    main()
