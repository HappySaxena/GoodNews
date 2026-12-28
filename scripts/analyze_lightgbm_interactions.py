"""Describe validation associations across two feature pairs; no causal claims."""
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

report = Path("reports/ranking")
columns = ["label", "smoothed_historical_ctr", "tfidf_cosine", "history_length", "prior_exposures", "missing_first_observation"]
frame = pq.read_table("data/processed/ranking/validation/features.parquet", columns=columns).to_pandas()
frame["prediction"] = np.load(report / "lightgbm_validation_probabilities.npy")
frame["ctr_bin"] = pd.cut(frame.smoothed_historical_ctr, [-np.inf, .01, .025, .04, .06, .10, np.inf])
frame["text_bin"] = pd.cut(frame.tfidf_cosine, [-np.inf, 0, .05, .15, .3, np.inf])
frame["history_bin"] = pd.cut(frame.history_length, [-1, 0, 5, 20, np.inf])
frame["exposure_bin"] = pd.cut(frame.prior_exposures, [-1, 0, 10, 100, np.inf])
for first, second, name in [("ctr_bin", "text_bin", "ctr_text"), ("history_bin", "exposure_bin", "history_exposure")]:
    table = frame.groupby([first, second], observed=True).agg(rows=("label", "size"), observed_ctr=("label", "mean"), mean_prediction=("prediction", "mean")).reset_index()
    table.to_csv(report / f"lightgbm_interaction_{name}.csv", index=False)
    pivot = table.pivot(index=first, columns=second, values="mean_prediction")
    fig, ax = plt.subplots(figsize=(8, 5)); image = ax.imshow(pivot.to_numpy(), aspect="auto")
    ax.set(xticks=range(len(pivot.columns)), yticks=range(len(pivot.index)),
           xticklabels=[str(x) for x in pivot.columns], yticklabels=[str(x) for x in pivot.index],
           xlabel=second, ylabel=first, title="Mean predicted probability by validation feature bins")
    plt.setp(ax.get_xticklabels(), rotation=35, ha="right")
    fig.colorbar(image, ax=ax); fig.tight_layout(); fig.savefig(report / f"lightgbm_interaction_{name}.png", dpi=140); plt.close(fig)
frame.groupby("missing_first_observation").agg(rows=("label", "size"), observed_ctr=("label", "mean"), mean_prediction=("prediction", "mean")).to_csv(report / "lightgbm_cold_start.csv")
