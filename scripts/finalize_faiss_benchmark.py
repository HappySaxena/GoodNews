"""Finalize saved full-validation FAISS passes after a JSON serialization failure."""
import json
from pathlib import Path
from time import perf_counter_ns

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from pulserank.benchmark_faiss import validation_queries
from pulserank.faiss_index import FaissArticleIndex, sha256
from pulserank.popularity import KS, load_eligible
from pulserank.train_two_tower import load_trained_retriever
from pulserank.two_tower import TwoTowerRetriever

threadpool_limits(limits=4)
root = Path("artifacts/two_tower")
processed = Path("data/processed")
report = Path("reports/faiss")
for kind in ("flat", "hnsw"):
    meta_path = Path("artifacts/faiss") / kind / "metadata.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta["index_sha256"] = sha256(meta_path.parent / "index.faiss")
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
index_meta = {kind: json.loads((Path("artifacts/faiss") / kind / "metadata.json").read_text(encoding="utf-8")) for kind in ("flat", "hnsw")}
(report / "index_metadata.json").write_text(json.dumps(index_meta, indent=2) + "\n", encoding="utf-8")

ann_path = report / "ann_recall.csv"
ann = pd.read_csv(ann_path)
latency = pd.read_csv(report / "latency.csv")
fallback = int(latency.iloc[0].fallback_queries)
total = int(latency.iloc[0].search_queries + fallback)
for i, row in ann.iterrows():
    if int(row.exact_neighbor_slots) == total * int(row.k):
        ann.loc[i, "neighbor_overlap"] -= fallback * int(row.k)
        ann.loc[i, "exact_neighbor_slots"] -= fallback * int(row.k)
        ann.loc[i, "ann_recall"] = ann.loc[i, "neighbor_overlap"] / ann.loc[i, "exact_neighbor_slots"]
ann.to_csv(ann_path, index=False)

retriever = load_trained_retriever(root / "training/base/best.pt", root, Path("artifacts/popularity"), processed)
eligible = load_eligible(processed / "temporal/article_eligibility.parquet")
flat = FaissArticleIndex.load(Path("artifacts/faiss/flat"), root / "training/base/best_article_embeddings.npy",
                              root / "article_ids.json", root / "training/base/best.pt", root / "article_features.npy", eligible)
rows, queries, _ = validation_queries(processed / "temporal/validation/impressions.parquet", retriever)
sample = np.sort(np.random.default_rng(42).choice([i for i, q in enumerate(queries) if q is not None], size=1024, replace=False))
vectors = np.load(root / "training/base/best_article_embeddings.npy", mmap_mode="r")
lookup = {nid: i for i, nid in enumerate(flat.ids)}
numpy_ms, faiss_ms, mismatches, set_mismatches, score_errors, ties = [], [], 0, 0, [], 0
for i in sample:
    history, _, _ = rows[i]
    start = perf_counter_ns()
    scores = vectors @ queries[i]
    order = TwoTowerRetriever._top_indices(scores, 500 + len(set(history)), flat.ids)
    expected = [flat.ids[j] for j in order if flat.ids[j] not in set(history)][:500]
    numpy_ms.append((perf_counter_ns() - start) / 1e6)
    start = perf_counter_ns()
    actual = flat.search(queries[i], 500, excluded=history)
    faiss_ms.append((perf_counter_ns() - start) / 1e6)
    actual_ids = [nid for nid, _ in actual]
    mismatches += expected != actual_ids
    set_mismatches += set(expected) != set(actual_ids)
    score_errors.extend(abs(float(scores[lookup[nid]]) - value) for nid, value in actual)
    ties += len(expected) == 500 and np.sum(scores == scores[lookup[expected[-1]]]) > 1
comparison = {"sample_seed": 42, "sample_size": int(len(sample)), "exact_id_mismatch_impressions": int(mismatches),
              "top_500_membership_mismatch_impressions": int(set_mismatches),
              "max_similarity_absolute_error": float(max(score_errors)),
              "sample_impressions_with_any_tied_boundary_score": int(ties),
              "numpy_exact_p50_ms": float(np.percentile(numpy_ms, 50)),
              "numpy_exact_p95_ms": float(np.percentile(numpy_ms, 95)),
              "flat_p50_ms": float(np.percentile(faiss_ms, 50)),
              "flat_p95_ms": float(np.percentile(faiss_ms, 95))}
(report / "exact_agreement.json").write_text(json.dumps(comparison, indent=2) + "\n", encoding="utf-8")

metrics = pd.read_csv(report / "recommendation_metrics.csv")
for metric, filename, ylabel in [("micro_recall_all", "recommendation_recall.png", "All-positive micro Recall@K"),
                                 ("catalogue_coverage", "coverage.png", "Catalogue coverage")]:
    fig, ax = plt.subplots(figsize=(8, 5))
    for name, group in metrics.groupby("model"):
        ax.plot(group.k, group[metric], marker="o", label=name)
    ax.set(xlabel="K", ylabel=ylabel); ax.legend(); fig.tight_layout(); fig.savefig(report / filename, dpi=140); plt.close(fig)
fig, ax = plt.subplots(figsize=(8, 5))
for name, group in ann.groupby("model"):
    ax.plot(group.k, group.ann_recall, marker="o", label=name)
ax.set(xlabel="K", ylabel="ANN overlap with FlatIP on neural queries"); ax.legend(); fig.tight_layout(); fig.savefig(report / "ann_recall.png", dpi=140); plt.close(fig)
at500 = ann[ann.k == 500]
fast = at500[at500.ann_recall >= .95]
if not fast.empty:
    selected_hnsw = min(fast.model, key=lambda name: float(latency[latency.model == name].iloc[0].warm_search_p50_ms))
else:
    selected_hnsw = at500.sort_values("ann_recall", ascending=False).iloc[0].model
hnsw_p50 = float(latency[latency.model == selected_hnsw].iloc[0].warm_search_p50_ms)
flat_p50 = float(latency[latency.model == "flat"].iloc[0].warm_search_p50_ms)
selected_index = selected_hnsw if float(at500[at500.model == selected_hnsw].iloc[0].ann_recall) >= .95 and hnsw_p50 < flat_p50 else "flat"
summary = {"selected_hnsw": selected_hnsw, "selected_index": selected_index,
           "selection_rule": "choose HNSW only if ANN Recall@500 >= 0.95 and warm p50 beats FlatIP; otherwise choose exact FlatIP",
           "exact_comparison": comparison, "validation_impressions": len(rows), "final_test_evaluated": False}
(report / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
print(json.dumps(summary, indent=2))
