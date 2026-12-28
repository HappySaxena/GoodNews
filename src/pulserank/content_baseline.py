"""Fit, tune and evaluate Phase 2B content retrieval on temporal validation."""
from __future__ import annotations

import argparse
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from pulserank.content import ArticleFeatures, ContentModel
from pulserank.popularity import KS, PopularityModel, load_artifact, load_eligible, load_titles
from pulserank.retrieval_eval import evaluate_retrieval_many

WEIGHTS = (0.25, 0.5, 0.75)


class ContentObserver:
    def __init__(self, model: ContentModel):
        self.model = model
        self.groups = defaultdict(Counter)
        self.fallback_impressions = 0
        self.missing_abstract_eligible = self.missing_abstract_hit_100 = 0
        self.example = self.failure = None

    def __call__(self, history, positive, eligible_positive, recommended):
        length = len(history)
        bucket = "0" if length == 0 else "1-5" if length <= 5 else "6-20" if length <= 20 else "21+"
        group = self.groups[bucket]
        group["impressions"] += 1
        group["eligible_positives"] += len(eligible_positive)
        group["all_positives"] += len(positive)
        group["hits_100"] += len(set(recommended[:100]) & eligible_positive)
        group["hits_500"] += len(set(recommended[:500]) & eligible_positive)
        fallback = self.model.is_fallback(history)
        self.fallback_impressions += fallback
        group["fallback_impressions"] += fallback
        missing = eligible_positive & self.model.features.missing_abstract
        self.missing_abstract_eligible += len(missing)
        self.missing_abstract_hit_100 += len(missing & set(recommended[:100]))
        if self.example is None and history and not fallback:
            cats = Counter(self.model.features.categories.get(nid, "[unknown]") for nid in history)
            self.example = {"history_length": length, "history_category_counts": dict(cats.most_common(5)),
                            "recommendations": self.model.recommend(history, 5)}
        if self.failure is None and eligible_positive and not (set(recommended[:100]) & eligible_positive):
            self.failure = {"history_length": length, "eligible_clicked_articles": [
                {"article_id": nid, "title": self.model.features.titles.get(nid, "")}
                for nid in sorted(eligible_positive)[:3]],
                "top_5_recommendations": [
                    {"article_id": nid, "title": self.model.features.titles.get(nid, "")}
                    for nid in recommended[:5]]}

    def summary(self):
        groups = {}
        for bucket in ("0", "1-5", "6-20", "21+"):
            c = self.groups[bucket]
            groups[bucket] = {"impressions": c["impressions"], "eligible_positives": c["eligible_positives"],
                              "micro_eligible_recall_100": c["hits_100"] / c["eligible_positives"] if c["eligible_positives"] else None,
                              "micro_eligible_recall_500": c["hits_500"] / c["eligible_positives"] if c["eligible_positives"] else None,
                              "fallback_impressions": c["fallback_impressions"]}
        return {"history_length_groups": groups, "fallback_impressions": self.fallback_impressions,
                "missing_abstract_eligible_positives": self.missing_abstract_eligible,
                "missing_abstract_hits_100": self.missing_abstract_hit_100,
                "missing_abstract_micro_eligible_recall_100": self.missing_abstract_hit_100 / self.missing_abstract_eligible if self.missing_abstract_eligible else None,
                "example": self.example, "failure_example": self.failure}


def _charts(comparison: pd.DataFrame, report: Path):
    for metric, filename, ylabel in [
        ("micro_recall_eligible", "recall_eligible.png", "Micro eligible Recall@K"),
        ("micro_recall_all", "recall_all.png", "Micro all-positive Recall@K"),
        ("catalogue_coverage", "catalogue_coverage.png", "Eligible catalogue coverage"),
    ]:
        fig, ax = plt.subplots(figsize=(9, 5))
        for name, group in comparison.groupby("model", sort=False):
            ax.plot(group.k, group[metric], marker="o", label=name)
        ax.set(xlabel="K", ylabel=ylabel, title=ylabel)
        ax.set_xticks(KS)
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(report / filename, dpi=140)
        plt.close(fig)


def run_content(processed: Path = Path("data/processed"), artifacts: Path = Path("artifacts/content"),
                report: Path = Path("reports/content"), popularity_artifacts: Path = Path("artifacts/popularity"),
                popularity_report: Path = Path("reports/baselines")) -> dict:
    report.mkdir(parents=True, exist_ok=True)
    split = json.loads((processed / "temporal/split_metadata.json").read_text(encoding="utf-8"))
    if split["chronology_violations"] or split["splits"]["train"]["timestamp_max"] >= split["validation_cutoff_first_impression"]:
        raise ValueError("invalid train/validation chronology")
    eligible = load_eligible(processed / "temporal/article_eligibility.parquet")
    features = ArticleFeatures.fit(processed / "train/news.parquet", eligible)
    features.save(artifacts, train_end=split["splits"]["train"]["timestamp_max"])
    pop_selection = json.loads((popularity_report / "selection.json").read_text(encoding="utf-8"))
    counts, ctr = load_artifact(popularity_artifacts)
    fallback = PopularityModel(pop_selection["selected_strategy"], counts, ctr, eligible,
                               load_titles(processed / "train/news.parquet"), pop_selection["selected_alpha"])
    if set(features.ids) != set(fallback.eligible):
        raise ValueError("feature and popularity eligibility mismatch")
    models = {"text": ContentModel(features, fallback, "text"),
              "category": ContentModel(features, fallback, "category")}
    models.update({f"weighted_{w:g}": ContentModel(features, fallback, "weighted", w) for w in WEIGHTS})
    exposure_order = sorted(eligible, key=lambda nid: (counts.get(nid, (0, 0))[0], nid))
    tail = frozenset(exposure_order[:math.floor(len(exposure_order) * .8)])
    head = frozenset(exposure_order[-math.ceil(len(exposure_order) * .01):])
    observers = {name: ContentObserver(model) for name, model in models.items()}
    validation = processed / "temporal/validation/impressions.parquet"
    results = evaluate_retrieval_many(validation, models, models["text"], ks=KS,
                                      tail_ids=tail, head_ids=head, observers=observers)
    rows = [{"model": name, **metric} for name, result in results.items() for metric in result["rows"]]
    frame = pd.DataFrame(rows)
    frame.to_csv(report / "all_content_metrics.csv", index=False)
    tuning = frame[(frame.model.str.startswith("weighted_")) & (frame.k == 100)][["model", "micro_recall_all", "micro_recall_eligible"]].copy()
    tuning["weight"] = tuning.model.str.replace("weighted_", "", regex=False).astype(float)
    tuning.to_csv(report / "weight_tuning.csv", index=False)
    selected_weight = float(tuning.sort_values(["micro_recall_all", "weight"], ascending=[False, True]).iloc[0].weight)
    selected_name = f"weighted_{selected_weight:g}"
    selected = frame[frame.model.isin(["text", "category", selected_name])].copy()
    selected.loc[selected.model == selected_name, "model"] = "weighted_selected"
    baseline = pd.read_csv(popularity_report / "retrieval_metrics.csv")
    baseline = baseline.rename(columns={"strategy": "model"})
    baseline["model"] = "popularity_" + baseline["model"]
    comparison = pd.concat([selected, baseline], ignore_index=True, sort=False)
    comparison.to_csv(report / "comparison_metrics.csv", index=False)
    _charts(comparison, report)
    analysis = observers[selected_name].summary()
    (report / "analysis.json").write_text(json.dumps(analysis, indent=2) + "\n", encoding="utf-8")
    selection = {"selected_weight": selected_weight,
                 "criterion": "highest validation micro all-positive Recall@100 among weights 0.25, 0.5, 0.75; smaller weight breaks ties",
                 "selected_model": selected_name,
                 "selected_micro_recall_all_at_100": float(frame[(frame.model == selected_name) & (frame.k == 100)].iloc[0].micro_recall_all),
                 "eligible_catalogue_size": len(eligible), "vocabulary_size": len(features.vectorizer.vocabulary_),
                 "category_dimensions": features.category.shape[1], "fallback": pop_selection["selected_strategy"],
                 "test_evaluated": False, "latency_scope": results[selected_name]["latency_scope"]}
    (report / "selection.json").write_text(json.dumps(selection, indent=2) + "\n", encoding="utf-8")
    return selection


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--processed", type=Path, default=Path("data/processed"))
    parser.add_argument("--artifacts", type=Path, default=Path("artifacts/content"))
    parser.add_argument("--report", type=Path, default=Path("reports/content"))
    args = parser.parse_args()
    print(json.dumps(run_content(args.processed, args.artifacts, args.report), indent=2))


if __name__ == "__main__":
    main()
