"""Evaluate quota-based multi-source retrieval on temporal validation only."""
from __future__ import annotations

import argparse
import json
import math
from collections import Counter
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

from pulserank.faiss_index import sha256
from pulserank.multisource import ALLOCATIONS, SOURCES, SOURCE_VERSION, MultiSourceRetriever, SourceHit, load_selected
from pulserank.popularity import load_artifact
from pulserank.retrieval_eval import RetrievalAccumulator

BUDGETS = (100, 200, 500)


def _source_batch(retriever: MultiSourceRetriever, histories: list[list[str]]):
    """Score each source once for a block, then reuse its top-500 list."""
    n = len(histories)
    pop_lists, pop_ms = [], []
    for history in histories:
        start = perf_counter_ns()
        ids = retriever.popularity.recommend_ids(history, 500)
        pop_lists.append([SourceHit(nid, retriever.popularity.score(nid), "smoothed_ctr") for nid in ids])
        pop_ms.append((perf_counter_ns() - start) / 1e6)

    content = retriever.content
    start = perf_counter_ns()
    text_scores, cat_scores = content._scores(histories)
    shared_content_ms = (perf_counter_ns() - start) / 1e6 / n
    content_lists, content_ms = [], []
    for i, history in enumerate(histories):
        start = perf_counter_ns()
        if content.is_fallback(history):
            hits = [SourceHit(hit.article_id, hit.score, "popularity_fallback") for hit in pop_lists[i]]
        else:
            scores = .75 * text_scores[i] + .25 * cat_scores[i]
            order = content._top_indices(scores, 500 + len(set(history)))
            excluded = set(history)
            indices = [j for j in order if content.features.ids[j] not in excluded][:500]
            hits = [SourceHit(content.features.ids[j], float(scores[j]), "weighted_content_similarity") for j in indices]
        content_lists.append(hits)
        content_ms.append(shared_content_ms + (perf_counter_ns() - start) / 1e6)

    neural = retriever.neural
    model = neural.model
    device = next(model.parameters()).device
    start = perf_counter_ns()
    width = max(1, max(min(len(h), model.config.max_history) for h in histories))
    values = torch.zeros((n, width), dtype=torch.long, device=device)
    for i, history in enumerate(histories):
        for j, nid in enumerate(history[-model.config.max_history:]):
            values[i, j] = neural.article_lookup.get(nid, 0)
    with torch.inference_mode():
        users = model.encode_users(values, values.ne(0)).cpu().numpy()
    shared_neural_ms = (perf_counter_ns() - start) / 1e6 / n
    neural_lists, neural_ms = [], []
    for i, history in enumerate(histories):
        start = perf_counter_ns()
        if not values[i].ne(0).any():
            hits = [SourceHit(hit.article_id, hit.score, "popularity_fallback") for hit in pop_lists[i]]
        else:
            hits = [SourceHit(nid, score, "cosine_similarity")
                    for nid, score in neural.article_index.search(users[i], 500, excluded=history)]
        neural_lists.append(hits)
        neural_ms.append(shared_neural_ms + (perf_counter_ns() - start) / 1e6)
    return ([{"popularity": pop_lists[i], "content": content_lists[i], "neural": neural_lists[i]} for i in range(n)],
            [{"popularity": pop_ms[i], "content": content_ms[i], "neural": neural_ms[i]} for i in range(n)])


def _charts(frame: pd.DataFrame, out: Path):
    for metric, filename, ylabel in [("micro_recall_all", "recall_all.png", "All-positive micro Recall@K"),
                                     ("micro_recall_eligible", "recall_eligible.png", "Eligible micro Recall@K"),
                                     ("catalogue_coverage", "coverage.png", "Catalogue coverage"),
                                     ("latency_p50_ms", "latency.png", "End-to-end p50 ms")]:
        fig, ax = plt.subplots(figsize=(9, 5))
        for name, group in frame.groupby("allocation", sort=False):
            ax.plot(group.k, group[metric], marker="o", label=name)
        ax.set(xlabel="Final candidate budget K", ylabel=ylabel)
        ax.legend(fontsize=7)
        fig.tight_layout(); fig.savefig(out / filename, dpi=140); plt.close(fig)


def run(processed=Path("data/processed"), out=Path("reports/multisource"), batch_size=32):
    if batch_size < 1:
        raise ValueError("batch size must be positive")
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(min(4, torch.get_num_threads()))
    threadpool_limits(limits=4)
    retriever = load_selected(processed)
    counts, _ = load_artifact(Path("artifacts/popularity"))
    exposure_order = sorted(retriever.eligible, key=lambda nid: (counts.get(nid, (0, 0))[0], nid))
    tail = frozenset(exposure_order[:math.floor(.8 * len(exposure_order))])
    head = frozenset(exposure_order[-math.ceil(.01 * len(exposure_order)):])
    keys = [(name, k) for name in ALLOCATIONS for k in BUDGETS]
    acc = {key: RetrievalAccumulator(retriever.eligible, ks=(key[1],), tail_ids=tail, head_ids=head) for key in keys}
    diagnostics = {key: Counter() for key in keys}
    example = None
    seen = 0
    source = processed / "temporal/validation/impressions.parquet"
    for batch in pq.ParquetFile(source).iter_batches(batch_size=batch_size, columns=["history", "candidate_ids", "labels"]):
        histories, candidates, labels = (batch.column(i).to_pylist() for i in range(3))
        source_lists, source_ms = _source_batch(retriever, histories)
        for i, history in enumerate(histories):
            prepared = retriever.prepare_ranked(history, source_lists[i])
            positive = {nid for nid, label in zip(candidates[i], labels[i]) if label == 1}
            eligible_positive = (positive & retriever.eligible) - set(history)
            for name, percentages in ALLOCATIONS.items():
                for k in BUDGETS:
                    key = (name, k)
                    start = perf_counter_ns()
                    merged, info = retriever.merge(history, source_lists[i], k, percentages, details=False, prepared=prepared)
                    merge_ms = (perf_counter_ns() - start) / 1e6
                    active_sources = [s for s in SOURCES if info["quotas"][s]]
                    elapsed = merge_ms + sum(source_ms[i][s] for s in active_sources)
                    acc[key].add(history, candidates[i], labels[i], merged, elapsed)
                    record = diagnostics[key]
                    record["raw_quota_candidates"] += info["raw_quota_candidates"]
                    record["duplicate_quota_candidates"] += info["duplicate_quota_candidates"]
                    record["unfilled_slots"] += info["unfilled_slots"]
                    record["impressions_with_shortfall"] += info["unfilled_slots"] > 0
                    record["invalid_source_items_removed"] += info["invalid_source_items_removed"]
                    for pair, value in info["source_overlap"].items():
                        record[f"overlap_{pair}"] += value
                    for source_name, value in info["backfill_by_source"].items():
                        record[f"backfill_{source_name}"] += value
                    quota_sets = info["quota_sets"]
                    for source_name in SOURCES:
                        others = set().union(*(quota_sets[s] for s in SOURCES if s != source_name))
                        record[f"unique_positive_{source_name}"] += len(eligible_positive & (quota_sets[source_name] - others))
            if example is None and history:
                candidates_out, example_info = retriever.merge(history, source_lists[i], 100, ALLOCATIONS["pop50_content30_neural20"], prepared=prepared)
                example_info.pop("quota_sets")
                example = {"history_length": len(history), "top_10": candidates_out[:10], "diagnostics": example_info}
            seen += 1
        if seen % 5000 < batch_size:
            print(f"evaluated {seen} validation impressions", flush=True)
    split = json.loads((processed / "temporal/split_metadata.json").read_text(encoding="utf-8"))
    if seen != split["splits"]["validation"]["impressions"]:
        raise ValueError("validation impression count mismatch")
    rows, diagnostic_rows = [], []
    for name, k in keys:
        key = (name, k)
        metric = acc[key].finish()[0]
        if metric["all_positives"] != 48488 or metric["eligible_positives"] != 30319:
            raise ValueError("retrieval metric denominators differ from Phase 3C")
        rows.append({"allocation": name, **metric,
                     "long_tail_catalogue_coverage": metric["long_tail_unique_retrieved"] / len(tail)})
        c = diagnostics[key]
        diagnostic_rows.append({"allocation": name, "k": k, **dict(c),
                                "duplicate_candidate_rate": c["duplicate_quota_candidates"] / c["raw_quota_candidates"] if c["raw_quota_candidates"] else 0,
                                "source_overlap_denominator_impressions": seen})
    frame = pd.DataFrame(rows)
    frame.to_csv(out / "retrieval_metrics.csv", index=False)
    pd.DataFrame(diagnostic_rows).fillna(0).to_csv(out / "source_diagnostics.csv", index=False)
    _charts(frame, out)
    (out / "example_recommendations.json").write_text(json.dumps(example, indent=2) + "\n", encoding="utf-8")
    at500 = frame[frame.k == 500]
    selected = at500.sort_values(["micro_recall_all", "allocation"], ascending=[False, True]).iloc[0]
    selection = {"selected_allocation": selected.allocation,
                 "selected_percentages": dict(zip(SOURCES, ALLOCATIONS[selected.allocation])),
                 "criterion": "highest validation all-positive micro Recall@500; allocation name breaks ties",
                 "selected_recall_all_500": float(selected.micro_recall_all),
                 "validation_impressions": seen, "eligible_articles": len(retriever.eligible),
                 "fallback": "all empty or unusable source histories use selected smoothed CTR",
                 "latency_scope": "warm source retrieval plus merge per impression; shared batch feature work apportioned; excludes artifact loading, Parquet decoding and metric accumulation",
                 "reserved_test_evaluated": False}
    (out / "selection.json").write_text(json.dumps(selection, indent=2) + "\n", encoding="utf-8")
    versions = {"source_version": SOURCE_VERSION, "allocations": ALLOCATIONS, "budgets": BUDGETS,
                "popularity_counts_sha256": sha256(Path("artifacts/popularity/counts.parquet")),
                "popularity_selection_sha256": sha256(Path("reports/baselines/selection.json")),
                "content_index_sha256": sha256(Path("artifacts/content/article_index.parquet")),
                "content_text_sha256": sha256(Path("artifacts/content/article_text.npz")),
                "content_categories_sha256": sha256(Path("artifacts/content/article_categories.npz")),
                "content_vectorizer_sha256": sha256(Path("artifacts/content/tfidf.joblib")),
                "content_encoder_sha256": sha256(Path("artifacts/content/category_encoder.joblib")),
                "content_selection_sha256": sha256(Path("reports/content/selection.json")),
                "checkpoint_sha256": sha256(Path("artifacts/two_tower/training/base/best.pt")),
                "faiss_index_sha256": sha256(Path("artifacts/faiss/flat/index.faiss")),
                "faiss_selection_sha256": sha256(Path("reports/faiss/summary.json")),
                "split_metadata_sha256": sha256(processed / "temporal/split_metadata.json")}
    (out / "versions.json").write_text(json.dumps(versions, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(selection, indent=2))
    return selection


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--processed", type=Path, default=Path("data/processed"))
    parser.add_argument("--out", type=Path, default=Path("reports/multisource"))
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()
    run(args.processed, args.out, args.batch_size)


if __name__ == "__main__":
    main()
