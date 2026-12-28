"""Fit, tune and evaluate Phase 2A full-catalogue popularity retrieval."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import pyarrow.parquet as pq

from pulserank.popularity import KS, PopularityModel, fit_training_counts, load_eligible, load_titles, save_artifact
from pulserank.retrieval_eval import evaluate_retrieval

ALPHAS = (1.0, 10.0, 100.0, 1000.0)
STRATEGIES = ("clicks", "exposures", "smoothed_ctr")
SELECTION_K = 100


def _plot_metrics(frame: pd.DataFrame, report: Path):
    for metric, ylabel, filename in [
        ("micro_recall_eligible", "Micro recall over eligible positives", "recall_eligible.png"),
        ("micro_recall_all", "Micro recall over all positives", "recall_all.png"),
        ("catalogue_coverage", "Fraction of eligible catalogue recommended", "catalogue_coverage.png"),
        ("long_tail_slot_fraction", "Fraction of retrieval slots in exposure tail", "long_tail_slots.png"),
    ]:
        fig, ax = plt.subplots(figsize=(8, 5))
        for strategy, rows in frame.groupby("strategy", sort=False):
            ax.plot(rows.k, rows[metric], marker="o", label=strategy)
        ax.set(xlabel="K", ylabel=ylabel, title=ylabel)
        ax.set_xticks(KS)
        ax.legend()
        fig.tight_layout()
        fig.savefig(report / filename, dpi=140)
        plt.close(fig)


def run_baselines(processed: Path = Path("data/processed"), artifacts: Path = Path("artifacts/popularity"),
                  report: Path = Path("reports/baselines")) -> dict:
    report.mkdir(parents=True, exist_ok=True)
    split = json.loads((processed / "temporal/split_metadata.json").read_text(encoding="utf-8"))
    if split["chronology_violations"] or split["splits"]["train"]["timestamp_max"] >= split["validation_cutoff_first_impression"]:
        raise ValueError("invalid temporal split chronology")
    train_file = processed / "temporal/train/candidates.parquet"
    val_file = processed / "temporal/validation/impressions.parquet"
    counts, global_ctr = fit_training_counts(train_file)
    if sum(v[0] for v in counts.values()) != split["splits"]["train"]["candidates"]:
        raise ValueError("training exposure count differs from split metadata")
    if sum(v[1] for v in counts.values()) != split["splits"]["train"]["clicks"]:
        raise ValueError("training click count differs from split metadata")
    save_artifact(artifacts, counts, global_ctr, split["splits"]["train"]["timestamp_max"])
    eligible = load_eligible(processed / "temporal/article_eligibility.parquet")
    if len(eligible) != split["article_availability"]["known_before_validation"]:
        raise ValueError("eligible pool differs from split metadata")
    titles = load_titles(processed / "train/news.parquet")
    # Tail is the bottom 80% of eligible IDs by training exposure, with ID
    # ordering resolving exposure ties. Head is the top 1% by exposure.
    exposure_order = sorted(eligible, key=lambda nid: (counts.get(nid, (0, 0))[0], nid))
    tail = frozenset(exposure_order[:math.floor(len(exposure_order) * .8)])
    head = frozenset(exposure_order[-math.ceil(len(exposure_order) * .01):])
    tuning = []
    for alpha in ALPHAS:
        model = PopularityModel("smoothed_ctr", counts, global_ctr, eligible, titles, alpha)
        result = evaluate_retrieval(val_file, model, ks=(SELECTION_K,), tail_ids=tail, head_ids=head)["rows"][0]
        tuning.append({"alpha": alpha, "micro_recall_all_at_100": result["micro_recall_all"],
                       "micro_recall_eligible_at_100": result["micro_recall_eligible"]})
    selected_alpha = sorted(tuning, key=lambda r: (-r["micro_recall_all_at_100"], r["alpha"]))[0]["alpha"]
    pd.DataFrame(tuning).to_csv(report / "alpha_tuning.csv", index=False)
    rows = []
    for strategy in STRATEGIES:
        model = PopularityModel(strategy, counts, global_ctr, eligible, titles, selected_alpha)
        result = evaluate_retrieval(val_file, model, ks=KS, tail_ids=tail, head_ids=head)
        rows.extend({"strategy": strategy, "alpha": selected_alpha if strategy == "smoothed_ctr" else None, **r}
                    for r in result["rows"])
    frame = pd.DataFrame(rows)
    frame.to_csv(report / "retrieval_metrics.csv", index=False)
    _plot_metrics(frame, report)
    at_100 = frame[frame.k == SELECTION_K]
    selected = sorted(at_100.to_dict("records"), key=lambda r: (-r["micro_recall_all"], STRATEGIES.index(r["strategy"])))[0]
    selection = {"selected_strategy": selected["strategy"], "selected_alpha": selected_alpha,
                 "criterion": "highest validation micro recall over all clicked candidates at K=100; strategy order resolves ties",
                 "selected_micro_recall_all_at_100": selected["micro_recall_all"],
                 "train_global_ctr": global_ctr, "eligible_catalogue_size": len(eligible),
                 "tail_definition": "bottom 80% of eligible IDs by temporal-train exposure count; article ID breaks ties",
                 "head_definition": "top 1% of eligible IDs by temporal-train exposure count; article ID breaks ties",
                 "history_exclusion": "exclude every article ID in that impression's original pre-impression click history",
                 "test_evaluated": False, "latency_scope": result["latency_scope"]}
    (report / "selection.json").write_text(json.dumps(selection, indent=2) + "\n", encoding="utf-8")
    return selection


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--processed", type=Path, default=Path("data/processed"))
    parser.add_argument("--artifacts", type=Path, default=Path("artifacts/popularity"))
    parser.add_argument("--report", type=Path, default=Path("reports/baselines"))
    args = parser.parse_args()
    print(json.dumps(run_baselines(args.processed, args.artifacts, args.report), indent=2))


if __name__ == "__main__":
    main()
