"""Build FAISS indexes and benchmark exact/ANN retrieval on temporal validation."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter_ns

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
from threadpoolctl import threadpool_limits

from pulserank.faiss_index import FaissArticleIndex, IndexConfig, build_index
from pulserank.evaluate_two_tower import check_artifacts
from pulserank.popularity import KS, load_eligible
from pulserank.retrieval_eval import RetrievalAccumulator
from pulserank.train_two_tower import load_trained_retriever
from pulserank.two_tower import TwoTowerRetriever


def validation_queries(path, retriever, batch_size=128):
    """Encode original impression-local histories once, in bounded torch batches."""
    rows, queries, encode_ms = [], [], []
    model, lookup = retriever.model, retriever.index
    device = next(model.parameters()).device
    for batch in pq.ParquetFile(path).iter_batches(batch_size=batch_size, columns=["history", "candidate_ids", "labels"]):
        histories, candidates, labels = (batch.column(i).to_pylist() for i in range(3))
        start = perf_counter_ns()
        width = max(1, max(min(len(h), model.config.max_history) for h in histories))
        values = torch.zeros((len(histories), width), dtype=torch.long, device=device)
        for i, history in enumerate(histories):
            for j, nid in enumerate(history[-model.config.max_history:]):
                values[i, j] = lookup.get(nid, 0)
        with torch.inference_mode():
            encoded = model.encode_users(values, values.ne(0)).cpu().numpy()
        duration = (perf_counter_ns() - start) / 1e6 / len(histories)
        for i, history in enumerate(histories):
            rows.append((history, candidates[i], labels[i]))
            queries.append(encoded[i] if values[i].ne(0).any() else None)
            encode_ms.append(duration if queries[-1] is not None else 0.0)
    return rows, queries, encode_ms


def run(processed=Path("data/processed"), feature_root=Path("artifacts/two_tower"),
        index_root=Path("artifacts/faiss"), report=Path("reports/faiss"),
        m=16, ef_construction=100, ef_values=(600, 1200)):
    import faiss
    if not ef_values or len(set(ef_values)) != len(ef_values) or min(ef_values) < 1:
        raise ValueError("provide distinct positive efSearch values")
    faiss.omp_set_num_threads(4)
    threadpool_limits(limits=4)
    torch.set_num_threads(min(4, torch.get_num_threads()))
    report.mkdir(parents=True, exist_ok=True)
    checkpoint = feature_root / "training/base/best.pt"
    embeddings_path = feature_root / "training/base/best_article_embeddings.npy"
    ids_path = feature_root / "article_ids.json"
    features_path = feature_root / "article_features.npy"
    eligible = load_eligible(processed / "temporal/article_eligibility.parquet")
    retriever = load_trained_retriever(checkpoint, feature_root, Path("artifacts/popularity"), processed)
    check_artifacts(retriever, checkpoint, feature_root, processed)
    metadata = {}
    for name, cfg in {"flat": IndexConfig("flat"), "hnsw": IndexConfig("hnsw", m, ef_construction, ef_values[0])}.items():
        output = index_root / name
        metadata[name] = build_index(embeddings_path, ids_path, eligible, checkpoint, features_path, output, cfg)
    flat = FaissArticleIndex.load(index_root / "flat", embeddings_path, ids_path, checkpoint, features_path, eligible)
    hnsw = FaissArticleIndex.load(index_root / "hnsw", embeddings_path, ids_path, checkpoint, features_path, eligible)
    rows, queries, encode_ms = validation_queries(processed / "temporal/validation/impressions.parquet", retriever)
    split = json.loads((processed / "temporal/split_metadata.json").read_text(encoding="utf-8"))
    if len(rows) != split["splits"]["validation"]["impressions"]:
        raise ValueError("validation impression count differs from Phase 1C")
    article_position = {nid: i for i, nid in enumerate(flat.ids)}
    exact_positions = np.full((len(rows), max(KS)), -1, dtype=np.int32)
    configurations = [("flat", flat)] + [(f"hnsw_ef{ef}", hnsw) for ef in ef_values]
    all_metrics, ann_metrics, timing = [], [], []
    for name, index in configurations:
        if name.startswith("hnsw"):
            index.index.hnsw.efSearch = int(name.split("ef")[-1])
        acc = RetrievalAccumulator(eligible, KS)
        search_ms, end_ms = [], []
        overlaps = {k: 0 for k in KS}
        denominator = {k: 0 for k in KS}
        for row_number, ((history, candidates, labels), user, encoding) in enumerate(zip(rows, queries, encode_ms)):
            start = perf_counter_ns()
            if user is None:
                recommended = retriever.fallback.recommend_ids(history, max(KS))
                search_duration = 0.0
            else:
                result = index.search(user, max(KS), excluded=history)
                recommended = [nid for nid, _ in result]
                search_duration = (perf_counter_ns() - start) / 1e6
                search_ms.append(search_duration)
            end_duration = (perf_counter_ns() - start) / 1e6 + encoding
            end_ms.append(end_duration)
            acc.add(history, candidates, labels, recommended, end_duration)
            mapped = np.asarray([article_position[nid] for nid in recommended], dtype=np.int32)
            if name == "flat":
                exact_positions[row_number, :len(mapped)] = mapped
            elif user is not None:
                for k in KS:
                    baseline = set(exact_positions[row_number, :k]) - {-1}
                    current = set(mapped[:k])
                    overlaps[k] += len(baseline & current)
                    denominator[k] += len(baseline)
            if (row_number + 1) % 5000 == 0:
                print(f"{name}: {row_number + 1}/{len(rows)} impressions", flush=True)
        all_metrics.extend({"model": name, **item} for item in acc.finish())
        timing.append({"model": name, "warm_search_p50_ms": float(np.percentile(search_ms, 50)),
                       "warm_search_p95_ms": float(np.percentile(search_ms, 95)),
                       "end_to_end_p50_ms": float(np.percentile(end_ms, 50)),
                       "end_to_end_p95_ms": float(np.percentile(end_ms, 95)),
                       "search_queries": len(search_ms), "fallback_queries": len(rows) - len(search_ms)})
        if name != "flat":
            ann_metrics.extend({"model": name, "k": k, "ann_recall": overlaps[k] / denominator[k],
                                "neighbor_overlap": overlaps[k], "exact_neighbor_slots": denominator[k]}
                               for k in KS)
    # Existing NumPy exact scorer compared on a reproducible whole-impression subset.
    rng = np.random.default_rng(42)
    sample = np.sort(rng.choice([i for i, q in enumerate(queries) if q is not None], size=1024, replace=False))
    vectors = np.load(embeddings_path, mmap_mode="r")
    numpy_ms, flat_ms, mismatches, set_mismatches, score_errors, tied_boundaries = [], [], 0, 0, [], 0
    for i in sample:
        history, _, _ = rows[i]
        start = perf_counter_ns()
        scores = vectors @ queries[i]
        order = TwoTowerRetriever._top_indices(scores, 500 + len(set(history)), flat.ids)
        expected = [flat.ids[j] for j in order if flat.ids[j] not in set(history)][:500]
        numpy_ms.append((perf_counter_ns() - start) / 1e6)
        start = perf_counter_ns()
        actual = flat.search(queries[i], 500, excluded=history)
        flat_ms.append((perf_counter_ns() - start) / 1e6)
        actual_ids = [nid for nid, _ in actual]
        mismatches += expected != actual_ids
        set_mismatches += set(expected) != set(actual_ids)
        score_errors.extend(abs(float(scores[article_position[nid]]) - value) for nid, value in actual)
        tied_boundaries += len(expected) == 500 and np.sum(scores == scores[article_position[expected[-1]]]) > 1
    comparison = {"sample_seed": 42, "sample_size": int(len(sample)), "exact_id_mismatch_impressions": int(mismatches),
                  "top_500_membership_mismatch_impressions": int(set_mismatches),
                  "max_similarity_absolute_error": float(max(score_errors)), "sample_impressions_with_any_tied_boundary_score": int(tied_boundaries),
                  "numpy_exact_p50_ms": float(np.percentile(numpy_ms, 50)), "numpy_exact_p95_ms": float(np.percentile(numpy_ms, 95)),
                  "flat_p50_ms": float(np.percentile(flat_ms, 50)), "flat_p95_ms": float(np.percentile(flat_ms, 95))}
    pd.DataFrame(all_metrics).to_csv(report / "recommendation_metrics.csv", index=False)
    pd.DataFrame(ann_metrics).to_csv(report / "ann_recall.csv", index=False)
    pd.DataFrame(timing).to_csv(report / "latency.csv", index=False)
    (report / "index_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    (report / "exact_agreement.json").write_text(json.dumps(comparison, indent=2) + "\n", encoding="utf-8")
    frame = pd.DataFrame(all_metrics)
    fig, ax = plt.subplots(figsize=(8, 5))
    for name, group in frame.groupby("model"):
        ax.plot(group.k, group.micro_recall_all, marker="o", label=name)
    ax.set(xlabel="K", ylabel="All-positive micro Recall@K"); ax.legend(); fig.tight_layout(); fig.savefig(report / "recommendation_recall.png", dpi=140); plt.close(fig)
    fig, ax = plt.subplots(figsize=(8, 5))
    for name, group in frame.groupby("model"):
        ax.plot(group.k, group.catalogue_coverage, marker="o", label=name)
    ax.set(xlabel="K", ylabel="Catalogue coverage"); ax.legend(); fig.tight_layout(); fig.savefig(report / "coverage.png", dpi=140); plt.close(fig)
    fig, ax = plt.subplots(figsize=(8, 5))
    for name, group in pd.DataFrame(ann_metrics).groupby("model"):
        ax.plot(group.k, group.ann_recall, marker="o", label=name)
    ax.set(xlabel="K", ylabel="ANN overlap with FlatIP"); ax.legend(); fig.tight_layout(); fig.savefig(report / "ann_recall.png", dpi=140); plt.close(fig)
    candidates = [r for r in ann_metrics if r["k"] == 500]
    fast = [r for r in candidates if r["ann_recall"] >= .95]
    if fast:
        selection = min(fast, key=lambda r: next(t["warm_search_p50_ms"] for t in timing if t["model"] == r["model"]))
    else:
        selection = max(candidates, key=lambda r: r["ann_recall"])
    flat_p50 = next(t["warm_search_p50_ms"] for t in timing if t["model"] == "flat")
    hnsw_p50 = next(t["warm_search_p50_ms"] for t in timing if t["model"] == selection["model"])
    selected_index = selection["model"] if selection["ann_recall"] >= .95 and hnsw_p50 < flat_p50 else "flat"
    summary = {"selected_hnsw": selection["model"], "selected_index": selected_index,
               "selection_rule": "choose HNSW only if ANN Recall@500 >= 0.95 and warm p50 beats FlatIP; otherwise choose exact FlatIP",
               "exact_comparison": comparison,
               "validation_impressions": len(rows), "final_test_evaluated": False}
    (report / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--m", type=int, default=16)
    parser.add_argument("--ef-construction", type=int, default=100)
    parser.add_argument("--ef-search", type=int, nargs="+", default=[600, 1200])
    args = parser.parse_args()
    run(m=args.m, ef_construction=args.ef_construction, ef_values=tuple(args.ef_search))


if __name__ == "__main__":
    main()
