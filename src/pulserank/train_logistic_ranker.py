"""Stream Phase 5A train, tune unweighted logistic ranker on logged validation."""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from time import perf_counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from pulserank.pointwise_ranker import (ALPHAS, CATEGORICAL, MODEL_FEATURES, NUMERIC,
                                        LogisticRanker, RankingPreprocessor, baseline_scores,
                                        new_classifier)
from pulserank.ranking_eval import GroupAccumulator, calibration_bins, pointwise_metrics, rank_one_group

PRED_SCHEMA = pa.schema([("impression_key", pa.string()), ("position", pa.int32()), ("news_id", pa.string()),
                         ("label", pa.int8()), ("logistic_probability", pa.float32()),
                         ("historical_smoothed_ctr", pa.float32()), ("tfidf_text", pa.float32()),
                         ("category_affinity", pa.float32()), ("weighted_content", pa.float32())])


def _frames(path: Path, columns: list[str], batch_size=50_000):
    for batch in pq.ParquetFile(path).iter_batches(batch_size=batch_size, columns=columns):
        yield batch.to_pandas()


def fit_models(train_path: Path, preprocessing: RankingPreprocessor, *, epochs=2, batch_size=50_000):
    models = {alpha: new_classifier(alpha) for alpha in ALPHAS}
    logs = []
    for epoch in range(epochs):
        start = perf_counter()
        rng = np.random.default_rng(42 + epoch)
        seen = clicks = batches = 0
        for frame in _frames(train_path, list(MODEL_FEATURES) + ["label"], batch_size):
            order = rng.permutation(len(frame))
            X = preprocessing.transform(frame.iloc[order])
            y = frame["label"].to_numpy(dtype=np.int8)[order]
            for model in models.values():
                model.partial_fit(X, y, classes=np.array([0, 1], dtype=np.int8))
            seen += len(y); clicks += int(y.sum()); batches += 1
        row = {"epoch": epoch + 1, "rows": seen, "clicks": clicks, "batches": batches,
               "duration_seconds": perf_counter() - start, "alphas": list(ALPHAS)}
        logs.append(row)
        print(json.dumps(row), flush=True)
    return models, logs


def tune(models, preprocessing, validation_path: Path, *, batch_size=50_000):
    sums = {alpha: 0.0 for alpha in models}
    rows = 0
    for frame in _frames(validation_path, list(MODEL_FEATURES) + ["label"], batch_size):
        X = preprocessing.transform(frame)
        y = frame["label"].to_numpy(dtype=np.float64)
        for alpha, model in models.items():
            p = np.clip(model.predict_proba(X)[:, 1], 1e-7, 1 - 1e-7)
            sums[alpha] += float((-y * np.log(p) - (1 - y) * np.log1p(-p)).sum())
        rows += len(y)
    tuning = [{"alpha": alpha, "validation_log_loss": value / rows, "validation_rows": rows}
              for alpha, value in sorted(sums.items())]
    selected = min(tuning, key=lambda item: (item["validation_log_loss"], item["alpha"]))["alpha"]
    return selected, tuning


def _bucket(length):
    return "0" if length == 0 else "1-5" if length <= 5 else "6-20" if length <= 20 else "21+"


def evaluate(ranker: LogisticRanker, validation_path: Path, groups_path: Path,
             report: Path, news_path: Path):
    file = pq.ParquetFile(validation_path)
    groups = pq.ParquetFile(groups_path)
    if file.num_row_groups != groups.num_row_groups:
        raise ValueError("ranking features and groups row-group counts differ")
    names = ("logistic", "historical_smoothed_ctr", "tfidf_text", "category_affinity", "weighted_content")
    accum = {name: GroupAccumulator() for name in names}
    segments = {name: {bucket: GroupAccumulator() for bucket in ("0", "1-5", "6-20", "21+")}
                for name in ("logistic", "historical_smoothed_ctr")}
    labels_all, probabilities, historical = [], [], []
    example = {"logistic_better": None, "historical_ctr_better": None, "both_miss_top10": None}
    titles_table = pq.read_table(news_path, columns=["news_id", "title"])
    titles = dict(zip(titles_table.column(0).to_pylist(), titles_table.column(1).to_pylist()))
    predictions_path = report / "validation_predictions.parquet"
    with pq.ParquetWriter(predictions_path, PRED_SCHEMA, compression="zstd") as writer:
        for rg in range(file.num_row_groups):
            frame = file.read_row_group(rg, columns=list(MODEL_FEATURES) +
                                        ["impression_key", "position", "news_id", "label"]).to_pandas()
            group_frame = groups.read_row_group(rg, columns=["impression_key", "group_size", "positive_count"]).to_pandas()
            probability = ranker.predict_proba(frame)
            scores = {"logistic": probability, **baseline_scores(frame)}
            y = frame["label"].to_numpy(dtype=np.int8)
            labels_all.append(y); probabilities.append(probability); historical.append(scores["historical_smoothed_ctr"])
            prediction_rows = {"impression_key": frame.impression_key.tolist(),
                               "position": frame.position.to_numpy(dtype=np.int32),
                               "news_id": frame.news_id.tolist(), "label": y}
            prediction_rows.update({"logistic_probability" if name == "logistic" else name: values.astype(np.float32)
                                    for name, values in scores.items()})
            writer.write_table(pa.Table.from_pydict(prediction_rows, schema=PRED_SCHEMA))
            cursor = 0
            for group in group_frame.itertuples(index=False):
                end = cursor + group.group_size
                if end > len(frame) or not (frame.impression_key.iloc[cursor:end] == group.impression_key).all():
                    raise ValueError("logged candidate group boundary changed")
                ids = frame.news_id.iloc[cursor:end].tolist()
                labels = y[cursor:end]
                if int(labels.sum()) != group.positive_count:
                    raise ValueError("group labels differ from Phase 5A")
                bucket = _bucket(int(frame.history_length.iloc[cursor]))
                results = {}
                for name in names:
                    row = rank_one_group(ids, labels, scores[name][cursor:end])
                    accum[name].add(row)
                    results[name] = row
                    if name in segments:
                        segments[name][bucket].add(row)
                if any(value is None for value in example.values()):
                    log_hit = int(any(nid in {ids[j] for j, label in enumerate(labels) if label} for nid in results["logistic"]["top_ids"][:10]))
                    ctr_hit = int(any(nid in {ids[j] for j, label in enumerate(labels) if label} for nid in results["historical_smoothed_ctr"]["top_ids"][:10]))
                    kind = "logistic_better" if log_hit and not ctr_hit else "historical_ctr_better" if ctr_hit and not log_hit else "both_miss_top10" if not log_hit and not ctr_hit else None
                    if kind and example[kind] is None:
                        positive_ids = [nid for nid, label in zip(ids, labels) if label]
                        example[kind] = {"history_length": int(frame.history_length.iloc[cursor]),
                                         "candidate_count": len(ids),
                                         "clicked": [{"article_id": nid, "title": titles.get(nid, "")} for nid in positive_ids[:5]],
                                         "logistic_top5": [{"article_id": nid, "title": titles.get(nid, "")} for nid in results["logistic"]["top_ids"][:5]],
                                         "historical_ctr_top5": [{"article_id": nid, "title": titles.get(nid, "")} for nid in results["historical_smoothed_ctr"]["top_ids"][:5]]}
                cursor = end
            if cursor != len(frame):
                raise ValueError("orphan validation candidate rows")
    y = np.concatenate(labels_all)
    p = np.concatenate(probabilities)
    ctr = np.concatenate(historical)
    pointwise = {"logistic": pointwise_metrics(y, p),
                 "historical_smoothed_ctr": pointwise_metrics(y, np.clip(ctr, 0, 1))}
    ranking = {name: accum[name].finish() for name in names}
    segment_rows = [{"model": name, "history_bucket": bucket, **item.finish()}
                    for name, buckets in segments.items() for bucket, item in buckets.items()]
    pd.DataFrame([{"model": name, **metrics} for name, metrics in ranking.items()]).to_csv(report / "ranking_metrics.csv", index=False)
    pd.DataFrame([{"model": name, **metrics} for name, metrics in pointwise.items()]).to_csv(report / "pointwise_metrics.csv", index=False)
    pd.DataFrame(segment_rows).to_csv(report / "history_segments.csv", index=False)
    (report / "examples.json").write_text(json.dumps(example, indent=2) + "\n", encoding="utf-8")
    bins = calibration_bins(y, p)
    pd.DataFrame(bins).to_csv(report / "calibration_bins.csv", index=False)
    fig, ax = plt.subplots(figsize=(6, 5))
    nonempty = [row for row in bins if row["count"]]
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", label="ideal")
    ax.plot([row["mean_prediction"] for row in nonempty], [row["observed_ctr"] for row in nonempty], marker="o", label="logistic")
    ax.set(xlabel="Mean predicted click probability", ylabel="Observed click rate", title="Validation reliability")
    ax.legend(); fig.tight_layout(); fig.savefig(report / "calibration.png", dpi=140); plt.close(fig)
    fig, ax = plt.subplots(figsize=(8, 5))
    ranking_frame = pd.read_csv(report / "ranking_metrics.csv")
    ax.barh(ranking_frame.model, ranking_frame.ndcg_10)
    ax.set(xlabel="Mean NDCG@10", title="Logged-impression ranking")
    fig.tight_layout(); fig.savefig(report / "ranking_comparison.png", dpi=140); plt.close(fig)
    return {"pointwise": pointwise, "ranking": ranking, "history_segments": segment_rows,
            "validation_rows": len(y), "validation_clicks": int(y.sum()),
            "validation_groups": ranking["logistic"]["groups"], "examples": example}


def coefficient_report(ranker: LogisticRanker, report: Path):
    names = ranker.preprocessing.transformed_feature_names()
    values = ranker.classifier.coef_[0]
    if len(names) != len(values):
        raise ValueError("coefficient count differs from transformed feature names")
    frame = pd.DataFrame({"feature": names, "coefficient": values})
    frame["feature_type"] = ["scaled_numeric" if i < len(NUMERIC) else "one_hot_category" for i in range(len(frame))]
    frame["raw_unit_coefficient"] = np.nan
    scale = ranker.preprocessing.scaler.scale_
    frame.loc[:len(NUMERIC)-1, "raw_unit_coefficient"] = values[:len(NUMERIC)] / scale
    frame.to_csv(report / "coefficients.csv", index=False)
    top = pd.concat([frame.nlargest(15, "coefficient"), frame.nsmallest(15, "coefficient")]).drop_duplicates("feature")
    fig, ax = plt.subplots(figsize=(9, 8))
    ax.barh(top.feature, top.coefficient)
    ax.set(xlabel="Coefficient per scaled numeric unit or one-hot membership", title="Logistic associations")
    fig.tight_layout(); fig.savefig(report / "coefficients.png", dpi=140); plt.close(fig)
    return {"intercept": float(ranker.classifier.intercept_[0]),
            "largest_positive": frame.nlargest(10, "coefficient").to_dict("records"),
            "largest_negative": frame.nsmallest(10, "coefficient").to_dict("records")}


def run(processed=Path("data/processed/ranking"), artifacts=Path("artifacts/ranking/logistic"),
        report=Path("reports/ranking"), *, epochs=2, batch_size=50_000, evaluate_only=False):
    if epochs < 1 or batch_size < 1:
        raise ValueError("epochs and batch size must be positive")
    report.mkdir(parents=True, exist_ok=True)
    train = processed / "train/features.parquet"
    validation = processed / "validation/features.parquet"
    schema_path = processed / "feature_schema.json"
    schema = json.loads(schema_path.read_text(encoding="utf-8"))
    if tuple(schema["model_features_ordered"]) != MODEL_FEATURES:
        raise ValueError("Phase 5A model feature order changed")
    if evaluate_only:
        ranker = LogisticRanker.load(artifacts, schema_path=schema_path)
        selected_alpha = ranker.alpha
        tuning = pd.read_csv(report / "regularization_tuning.csv").to_dict("records")
        training_log = json.loads((report / "training_log.json").read_text(encoding="utf-8"))
        preprocessing_seconds, logs = training_log["preprocessing_seconds"], training_log["epochs"]
        epochs, batch_size = len(logs), training_log["batch_size"]
        artifact_meta = json.loads((artifacts / "metadata.json").read_text(encoding="utf-8"))
    else:
        pre_start = perf_counter()
        preprocessing = RankingPreprocessor.fit_training(train, batch_size=batch_size)
        preprocessing_seconds = perf_counter() - pre_start
        models, logs = fit_models(train, preprocessing, epochs=epochs, batch_size=batch_size)
        selected_alpha, tuning = tune(models, preprocessing, validation, batch_size=batch_size)
        pd.DataFrame(tuning).to_csv(report / "regularization_tuning.csv", index=False)
        (report / "training_log.json").write_text(json.dumps({"preprocessing_seconds": preprocessing_seconds,
                                                                  "epochs": logs, "batch_size": batch_size}, indent=2) + "\n", encoding="utf-8")
        ranker = LogisticRanker(preprocessing, models[selected_alpha],
                                schema_sha256=hashlib.sha256(schema_path.read_bytes()).hexdigest(), alpha=selected_alpha)
        artifact_meta = ranker.save(artifacts)
    evaluation = evaluate(ranker, validation, processed / "validation/groups.parquet", report,
                          Path("data/processed/train/news.parquet"))
    coefficients = coefficient_report(ranker, report)
    summary = {"selected_alpha": selected_alpha, "selection_metric": "lowest validation unweighted log loss",
               "regularization_tuning": tuning, "training_rows": pq.ParquetFile(train).metadata.num_rows,
               "training_epochs": epochs, "preprocessing_seconds": preprocessing_seconds,
               "epoch_logs": logs, "validation": {k: evaluation[k] for k in
                                                    ("pointwise", "ranking", "validation_rows", "validation_clicks", "validation_groups")},
               "coefficient_summary": coefficients, "artifact": artifact_meta,
               "reserved_test_evaluated": False, "lightgbm_trained": False}
    (report / "logistic_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"selected_alpha": selected_alpha, "validation_log_loss": evaluation["pointwise"]["logistic"]["log_loss"],
                      "validation_ndcg_10": evaluation["ranking"]["logistic"]["ndcg_10"]}, indent=2))
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=50_000)
    parser.add_argument("--evaluate-only", action="store_true", help="load saved ranker and finish validation without refitting")
    args = parser.parse_args()
    run(epochs=args.epochs, batch_size=args.batch_size, evaluate_only=args.evaluate_only)


if __name__ == "__main__":
    main()
