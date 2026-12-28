"""Train Phase 5D LambdaMART on intact logged impression groups."""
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

from pulserank.lambdamart_ranker import LambdaMARTRanker
from pulserank.lightgbm_ranker import FEATURE_NAMES, LightGBMRanker
from pulserank.pointwise_ranker import CATEGORICAL, baseline_scores
from pulserank.ranking_features import MODEL_FEATURES
from pulserank.train_lightgbm_ranker import load_data, ranking_metrics

PROCESSED = Path("data/processed/ranking")
REPORT = Path("reports/ranking")
ARTIFACT = Path("artifacts/ranking/lambdamart")


def validate_groups(frame, groups):
    """Return LightGBM group sizes after proving complete contiguous impressions."""
    sizes = groups.group_size.to_numpy(dtype=np.int32)
    if len(sizes) == 0 or (sizes <= 0).any() or int(sizes.sum()) != len(frame):
        raise ValueError("invalid group sizes or candidate-row total")
    starts = np.r_[0, np.cumsum(sizes, dtype=np.int64)[:-1]]
    ends = starts + sizes
    keys = frame.impression_key.to_numpy()
    group_keys = groups.impression_key.to_numpy()
    if len(np.unique(group_keys)) != len(group_keys) or not np.array_equal(keys[starts], group_keys) or not np.array_equal(keys[ends-1], group_keys):
        raise ValueError("impression keys or group order differ")
    boundaries = np.ones(len(frame), dtype=bool)
    boundaries[starts] = False
    if np.any(keys[1:][boundaries[1:]] != keys[:-1][boundaries[1:]]):
        raise ValueError("noncontiguous impression rows")
    positions = frame.position.to_numpy()
    if not np.all(positions[starts] == 0) or np.any(positions[1:][boundaries[1:]] != positions[:-1][boundaries[1:]] + 1):
        raise ValueError("candidate position order changed")
    labels = frame.label.to_numpy(dtype=np.int8)
    if not np.isin(labels, (0, 1)).all() or not np.array_equal(np.add.reduceat(labels, starts), groups.positive_count.to_numpy()):
        raise ValueError("binary click labels or positive counts differ")
    informative = (groups.positive_count.to_numpy() > 0) & (groups.positive_count.to_numpy() < sizes)
    return sizes, {"groups": len(sizes), "candidate_rows": len(frame), "clicks": int(labels.sum()),
                   "informative_groups": int(informative.sum()), "uninformative_groups": int((~informative).sum())}


def main():
    REPORT.mkdir(parents=True, exist_ok=True)
    schema_path = PROCESSED / "feature_schema.json"
    schema = json.loads(schema_path.read_text(encoding="utf-8"))
    if tuple(schema["model_features_ordered"]) != MODEL_FEATURES:
        raise ValueError("Phase 5A feature order changed")
    start_time = perf_counter()
    train = load_data(PROCESSED / "train/features.parquet")
    valid = load_data(PROCESSED / "validation/features.parquet")
    train_groups = pq.read_table(PROCESSED / "train/groups.parquet").to_pandas()
    valid_groups = pq.read_table(PROCESSED / "validation/groups.parquet").to_pandas()
    train_sizes, train_audit = validate_groups(train, train_groups)
    valid_sizes, valid_audit = validate_groups(valid, valid_groups)
    categories = {name: sorted(train[name].fillna("[unknown]").astype(str).unique().tolist()) for name in CATEGORICAL}
    ranker = LambdaMARTRanker(categories=categories, schema_sha256=hashlib.sha256(schema_path.read_bytes()).hexdigest())
    xtrain, xvalid = ranker.transform(train), ranker.transform(valid)
    train_set = lgb.Dataset(xtrain, label=train.label.to_numpy(dtype=np.int8), group=train_sizes,
                            feature_name=FEATURE_NAMES, categorical_feature=list(CATEGORICAL), free_raw_data=True)
    valid_set = lgb.Dataset(xvalid, label=valid.label.to_numpy(dtype=np.int8), group=valid_sizes,
                            reference=train_set, free_raw_data=True)
    configs = [dict(learning_rate=.05, num_leaves=31, n_estimators=300),
               dict(learning_rate=.05, num_leaves=15, n_estimators=300)]
    tuning, candidates, histories = [], [], []
    for config in configs:
        begin = perf_counter()
        params = {"objective": "lambdarank", "metric": "ndcg", "ndcg_eval_at": [10, 5],
                  "lambdarank_truncation_level": 13, "label_gain": [0, 1],
                  "learning_rate": config["learning_rate"], "num_leaves": config["num_leaves"],
                  "max_bin": 127, "num_threads": 4, "verbosity": -1, "seed": 42,
                  "deterministic": True, "force_col_wise": True, "first_metric_only": True}
        history = {}
        model = lgb.train(params, train_set, num_boost_round=config["n_estimators"], valid_sets=[valid_set],
                          valid_names=["validation"], callbacks=[lgb.early_stopping(25, first_metric_only=True, verbose=False),
                                                                    lgb.record_evaluation(history)])
        prediction = model.predict(xvalid, num_threads=4)
        metrics, _, _ = ranking_metrics(valid, valid_groups, prediction)
        row = {**config, "best_iteration": model.best_iteration, "train_seconds": perf_counter()-begin,
               "built_in_ndcg_10": history["validation"]["ndcg@10"][model.best_iteration-1],
               "built_in_ndcg_5": history["validation"]["ndcg@5"][model.best_iteration-1],
               "existing_ndcg_10": metrics["ndcg_10"], "existing_ndcg_5": metrics["ndcg_5"]}
        print(json.dumps(row), flush=True)
        tuning.append(row); candidates.append(model); histories.append(history)
    choice = max(range(len(tuning)), key=lambda i: (tuning[i]["existing_ndcg_10"], tuning[i]["built_in_ndcg_10"]))
    ranker.model = candidates[choice]
    meta = ranker.save(ARTIFACT, {"selected": tuning[choice], "objective": "lambdarank", "label_gain": [0, 1],
                                 "truncation_level": 13, "early_stopping_metric": "validation ndcg@10", "patience": 25})
    loaded = LambdaMARTRanker.load(ARTIFACT, schema_path)
    consistency = float(np.max(np.abs(ranker.predict_scores(valid.iloc[:500])-loaded.predict_scores(valid.iloc[:500]))))
    if consistency > 1e-7:
        raise ValueError("saved LambdaMART prediction mismatch")
    latencies = {}
    for count in (100, 500):
        sample = valid.iloc[:count]
        durations = []
        for _ in range(30):
            tick = perf_counter(); loaded.predict_scores(sample); durations.append((perf_counter()-tick)*1000)
        latencies[str(count)] = {"median_ms": float(np.median(durations)), "p95_ms": float(np.percentile(durations, 95))}
    scores = loaded.predict_scores(valid)
    np.save(REPORT / "lambdamart_validation_scores.npy", scores.astype(np.float32))
    compare = {"lambdamart": scores, **baseline_scores(valid)}
    prior = pq.read_table(REPORT / "validation_predictions.parquet", columns=["logistic_probability"]).column(0).to_numpy()
    if len(prior) != len(valid):
        raise ValueError("Phase 5B comparison rows differ")
    compare["logistic"] = prior
    pointwise = np.load(REPORT / "lightgbm_validation_probabilities.npy")
    if len(pointwise) != len(valid):
        raise ValueError("Phase 5C comparison rows differ")
    compare["pointwise_lightgbm"] = pointwise
    ranking_rows, segments, failures = [], None, None
    for name, values in compare.items():
        metric, segment, examples = ranking_metrics(valid, valid_groups, values, detailed=name == "lambdamart")
        ranking_rows.append({"model": name, **metric})
        if name == "lambdamart": segments, failures = segment, examples
    selected = ranking_rows[0]
    comparisons = {row["model"]: {metric: {"absolute": selected[metric]-row[metric],
                                  "relative_pct": 100*(selected[metric]/row[metric]-1) if row[metric] else None}
                                  for metric in ("mrr", "ndcg_5", "ndcg_10", "group_auc", "precision_5", "precision_10")}
                   for row in ranking_rows[1:]}
    importance = pd.DataFrame({"feature": FEATURE_NAMES,
                               "gain": loaded.model.feature_importance(importance_type="gain"),
                               "split": loaded.model.feature_importance(importance_type="split")})
    importance.to_csv(REPORT / "lambdamart_feature_importance.csv", index=False)
    pointwise_importance = pd.read_csv(REPORT / "lightgbm_feature_importance.csv").set_index("feature")["gain"]
    gain_share = pd.DataFrame({"LambdaMART": importance.set_index("feature")["gain"] / importance.gain.sum(),
                               "Pointwise LightGBM": pointwise_importance / pointwise_importance.sum()}).fillna(0)
    top_names = gain_share.max(axis=1).nlargest(12).index
    ax = gain_share.loc[top_names].sort_values("LambdaMART").plot.barh(figsize=(9, 6))
    ax.set(xlabel="Share of total gain", title="Predictive gain importance (within-model shares)")
    plt.tight_layout(); plt.savefig(REPORT / "lambdamart_vs_pointwise_importance.png", dpi=140); plt.close()
    pd.DataFrame(ranking_rows).to_csv(REPORT / "lambdamart_ranking_metrics.csv", index=False)
    pd.DataFrame(tuning).to_csv(REPORT / "lambdamart_tuning.csv", index=False)
    (REPORT / "lambdamart_training_history.json").write_text(json.dumps(histories[choice], indent=2)+"\n", encoding="utf-8")
    for kind in ("gain", "split"):
        top = importance.nlargest(15, kind).sort_values(kind)
        fig, ax = plt.subplots(figsize=(8, 6)); ax.barh(top.feature, top[kind]); ax.set(title=f"LambdaMART {kind} importance", xlabel=kind)
        fig.tight_layout(); fig.savefig(REPORT / f"lambdamart_importance_{kind}.png", dpi=140); plt.close(fig)
    fig, ax = plt.subplots(figsize=(8, 4)); table = pd.DataFrame(ranking_rows)
    ax.barh(table.model, table.ndcg_10); ax.set(xlabel="NDCG@10", title="Logged validation impressions")
    fig.tight_layout(); fig.savefig(REPORT / "lambdamart_comparison.png", dpi=140); plt.close(fig)
    fig, ax = plt.subplots(figsize=(7, 4)); hist = histories[choice]["validation"]
    ax.plot(hist["ndcg@5"], label="LightGBM NDCG@5"); ax.plot(hist["ndcg@10"], label="LightGBM NDCG@10")
    ax.axvline(tuning[choice]["best_iteration"]-1, color="gray", linestyle="--")
    ax.set(xlabel="Iteration", ylabel="NDCG", title="Validation training curves"); ax.legend()
    fig.tight_layout(); fig.savefig(REPORT / "lambdamart_training_curve.png", dpi=140); plt.close(fig)
    output = {"train_group_audit": train_audit, "validation_group_audit": valid_audit,
              "uninformative_group_policy": "retain intact; zero positive-negative pairs contribute no pairwise gradient",
              "selection_metric": "validation NDCG@10", "selected_configuration": tuning[choice], "tuning": tuning,
              "ranking": ranking_rows, "comparisons": comparisons, "history_segments": segments,
              "failure_cases": failures, "latency": latencies, "loading_max_score_difference": consistency,
              "artifact": meta, "total_seconds": perf_counter()-start_time, "reserved_test_evaluated": False}
    (REPORT / "lambdamart_summary.json").write_text(json.dumps(output, indent=2)+"\n", encoding="utf-8")
    print(json.dumps({"selected": tuning[choice], "ranking": selected, "latency": latencies}, indent=2))


if __name__ == "__main__":
    main()
