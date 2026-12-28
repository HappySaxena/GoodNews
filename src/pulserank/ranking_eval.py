"""Pointwise and logged-impression ranking metrics for Phase 5B."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.stats import rankdata
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score


def rank_one_group(article_ids, labels, scores):
    """Return per-impression ranking metrics; score ties break by article ID."""
    if not (len(article_ids) == len(labels) == len(scores)) or not article_ids:
        raise ValueError("invalid ranking group")
    ids = np.asarray(article_ids, dtype=str)
    y = np.asarray(labels, dtype=np.int8)
    score = np.asarray(scores, dtype=np.float64)
    if not np.isfinite(score).all() or not np.isin(y, [0, 1]).all():
        raise ValueError("nonfinite score or invalid label")
    order = np.lexsort((ids, -score))
    ranked = y[order]
    positives = int(y.sum())
    first = np.flatnonzero(ranked)
    mrr = 1 / (int(first[0]) + 1) if len(first) else 0.0
    result = {"mrr": mrr, "positives": positives, "candidates": len(y), "top_ids": ids[order].tolist()}
    for k in (5, 10):
        take = min(k, len(y))
        gains = ranked[:take] / np.log2(np.arange(2, take + 2))
        ideal_count = min(positives, k)
        ideal = float((1 / np.log2(np.arange(2, ideal_count + 2))).sum()) if ideal_count else 0.0
        result[f"ndcg_{k}"] = float(gains.sum() / ideal) if ideal else 0.0
        result[f"precision_{k}"] = float(ranked[:take].sum() / take)
    if 0 < positives < len(y):
        # Average ranks give a tie-aware pairwise AUC; article-ID tie break is
        # only for display/ranking metrics, not for AUC.
        ranks = rankdata(score, method="average")
        result["group_auc"] = float((ranks[y == 1].sum() - positives * (positives + 1) / 2) /
                                    (positives * (len(y) - positives)))
    else:
        result["group_auc"] = None
    return result


@dataclass
class GroupAccumulator:
    groups: int = 0
    defined_auc_groups: int = 0
    sums: dict = field(default_factory=lambda: {name: 0.0 for name in
                          ("mrr", "ndcg_5", "ndcg_10", "precision_5", "precision_10", "group_auc")})

    def add(self, row):
        self.groups += 1
        for name in ("mrr", "ndcg_5", "ndcg_10", "precision_5", "precision_10"):
            self.sums[name] += row[name]
        if row["group_auc"] is not None:
            self.sums["group_auc"] += row["group_auc"]
            self.defined_auc_groups += 1

    def finish(self):
        if not self.groups:
            raise ValueError("no ranking groups")
        return {"groups": self.groups, "defined_auc_groups": self.defined_auc_groups,
                "undefined_auc_groups": self.groups - self.defined_auc_groups,
                **{name: self.sums[name] / self.groups for name in
                   ("mrr", "ndcg_5", "ndcg_10", "precision_5", "precision_10")},
                "group_auc": self.sums["group_auc"] / self.defined_auc_groups if self.defined_auc_groups else None}


def pointwise_metrics(labels, probabilities):
    y = np.asarray(labels, dtype=np.int8)
    p = np.asarray(probabilities, dtype=np.float64)
    if len(y) != len(p) or not np.isfinite(p).all() or (p < 0).any() or (p > 1).any():
        raise ValueError("invalid pointwise predictions")
    return {"rows": len(y), "clicks": int(y.sum()), "log_loss": float(log_loss(y, p, labels=[0, 1])),
            "roc_auc": float(roc_auc_score(y, p)) if 0 < y.sum() < len(y) else None,
            "pr_auc": float(average_precision_score(y, p)) if y.sum() else None,
            "brier_score": float(brier_score_loss(y, p))}


def calibration_bins(labels, probabilities, bins=10):
    y, p = np.asarray(labels), np.asarray(probabilities)
    edges = np.linspace(0, 1, bins + 1)
    positions = np.minimum(np.searchsorted(edges, p, side="right") - 1, bins - 1)
    rows = []
    for i in range(bins):
        mask = positions == i
        rows.append({"bin": i, "lower": float(edges[i]), "upper": float(edges[i + 1]),
                     "count": int(mask.sum()), "mean_prediction": float(p[mask].mean()) if mask.any() else None,
                     "observed_ctr": float(y[mask].mean()) if mask.any() else None})
    return rows
