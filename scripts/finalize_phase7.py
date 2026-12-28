"""Assemble frozen Phase 7 comparisons and figures from measured outputs."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

OUT = Path("reports/final")

def main():
    test = pd.read_csv(OUT / "retrieval_metrics_sample.csv")
    test["long_tail_catalogue_coverage"] = test.long_tail_unique_retrieved / int(.8*51282)
    test.to_csv(OUT / "retrieval_metrics_sample.csv", index=False)
    sources = [
        ("popularity", "reports/baselines/retrieval_metrics.csv", "strategy", "smoothed_ctr"),
        ("content", "reports/content/all_content_metrics.csv", "model", "weighted_0.75"),
        ("neural", "reports/neural/evaluation/two_tower_metrics.csv", "model", "two_tower"),
        ("full", "reports/multisource/retrieval_metrics.csv", "allocation", "pop70_content20_neural10"),
    ]
    valid_rows = []
    for name, path, column, value in sources:
        frame = pd.read_csv(path)
        frame = frame[frame[column] == value].copy()
        if name == "full":
            # Phase 4B validation used separately allocated K=100/200 lists;
            # Phase 7 reports prefixes of the frozen K=500 candidate list.
            frame = frame[frame.k == 500]
        frame["model"] = name
        valid_rows.append(frame)
    validation = pd.concat(valid_rows, ignore_index=True)
    compare = test.merge(validation, on=["model", "k"], how="left", suffixes=("_test_sample", "_validation"))
    for field in ("micro_recall_all", "micro_recall_eligible", "catalogue_coverage"):
        compare[f"{field}_change"] = compare[f"{field}_test_sample"]-compare[f"{field}_validation"]
    compare.to_csv(OUT / "retrieval_validation_vs_test.csv", index=False)
    fig, ax = plt.subplots(figsize=(8, 5))
    for name, group in test.groupby("model", sort=False):
        ax.plot(group.k, group.micro_recall_all, marker="o", label=name)
    ax.set(xlabel="K", ylabel="All-positive micro Recall@K", title="Held-out retrieval on fixed 2,048-impression sample")
    ax.legend(); fig.tight_layout(); fig.savefig(OUT / "test_retrieval_recall.png", dpi=140); plt.close(fig)
    ablation = pd.read_csv(OUT / "ablation_feed_metrics.csv")
    fig, ax = plt.subplots(figsize=(9, 5))
    for name, group in ablation.groupby("ablation", sort=False):
        ax.plot(group.k, group.micro_recall_all, marker="o", label=name)
    ax.set(xlabel="Feed size", xticks=[10, 20], ylabel="Observed-click all-positive micro recall",
           title="Held-out generated-feed ablations")
    ax.legend(fontsize=8); fig.tight_layout(); fig.savefig(OUT / "ablation_recall.png", dpi=140); plt.close(fig)
    latency = json.loads((OUT / "latency.json").read_text())
    stages = [name for name in ("user_embedding", "candidate_retrieval", "feature_construction", "ranking", "reranking", "complete_pipeline")]
    fig, ax = plt.subplots(figsize=(9, 5))
    positions = np.arange(len(stages))
    ax.barh(positions-.2, [latency[name]["p50_ms"] for name in stages], height=.4, label="p50")
    ax.barh(positions+.2, [latency[name]["p95_ms"] for name in stages], height=.4, label="p95")
    ax.set(yticks=positions, yticklabels=stages, xlabel="Observed milliseconds", title="Warm CPU latency; complete pipeline measured directly")
    ax.legend(); fig.tight_layout(); fig.savefig(OUT / "latency_breakdown.png", dpi=140); plt.close(fig)
    summary = {"frozen_configuration": "reports/final/frozen_configuration.json",
               "test_eligibility_full": json.loads((OUT / "test_eligibility_full.json").read_text()),
               "test_catalogue": json.loads(Path("artifacts/final/test_catalogue/metadata.json").read_text()),
               "logged_ranking_test": pd.read_csv(OUT / "logged_ranking_metrics.csv").to_dict("records"),
               "pointwise_probability_test": pd.read_csv(OUT / "pointwise_probability_metrics.csv").to_dict("records"),
               "logged_reranking_test": pd.read_csv(OUT / "logged_reranking_metrics.csv").to_dict("records"),
               "retrieval_sample_size": 2048, "retrieval_sample": test.to_dict("records"),
               "feed_ablations": ablation.to_dict("records"),
               "ablation_diversity": pd.read_csv(OUT / "ablation_diversity.csv").to_dict("records"),
               "latency": latency, "test_based_tuning": False}
    (OUT / "final_metrics.json").write_text(json.dumps(summary, indent=2)+"\n", encoding="utf-8")
    print("final figures and comparisons saved")

if __name__ == "__main__":
    main()
