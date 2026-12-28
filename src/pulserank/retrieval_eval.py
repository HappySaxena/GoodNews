"""Full-catalogue retrieval metrics shared by popularity and content models."""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import pyarrow.parquet as pq

from pulserank.popularity import KS


class RetrievalAccumulator:
    def __init__(self, eligible, ks=KS, *, tail_ids=frozenset(), head_ids=frozenset(), observer=None):
        self.eligible = eligible
        self.ks = tuple(sorted(set(ks)))
        if not self.ks or self.ks[0] < 1:
            raise ValueError("K values must be positive")
        self.tail_ids, self.head_ids, self.observer = tail_ids, head_ids, observer
        self.totals = {k: defaultdict(float) for k in self.ks}
        self.catalogue = {k: set() for k in self.ks}
        self.latencies_ms = []
        self.positive_total = self.eligible_total = self.impressions = 0
        self.no_eligible = self.no_positive = 0

    def add(self, history, ids, labels, recommended, latency_ms):
        if len(ids) != len(labels):
            raise ValueError("candidate/label length mismatch")
        self.impressions += 1
        positive = {nid for nid, label in zip(ids, labels) if label == 1}
        eligible_positive = (positive & self.eligible) - set(history)
        self.positive_total += len(positive)
        self.eligible_total += len(eligible_positive)
        self.no_eligible += not eligible_positive
        self.no_positive += not positive
        self.latencies_ms.append(latency_ms)
        if self.observer is not None:
            self.observer(history, positive, eligible_positive, recommended)
        recommended_set = set()
        hit_count = tail_count = tail_hits = head_count = position = 0
        for k in self.ks:
            for nid in recommended[position:k]:
                recommended_set.add(nid)
                if nid in eligible_positive:
                    hit_count += 1
                    tail_hits += nid in self.tail_ids
                tail_count += nid in self.tail_ids
                head_count += nid in self.head_ids
            position = k
            entry = self.totals[k]
            entry["hits"] += hit_count
            entry["macro_eligible_sum"] += hit_count / len(eligible_positive) if eligible_positive else 0
            entry["macro_all_sum"] += hit_count / len(positive) if positive else 0
            entry["slots"] += len(recommended[:k])
            entry["tail_slots"] += tail_count
            entry["head_slots"] += head_count
            entry["tail_hits"] += tail_hits
            self.catalogue[k].update(recommended_set)

    def finish(self):
        if not self.impressions:
            raise ValueError("empty evaluation file")
        results = []
        for k in self.ks:
            t, unique = self.totals[k], self.catalogue[k]
            results.append({"k": k, "impressions": self.impressions,
                            "all_positives": self.positive_total, "eligible_positives": self.eligible_total,
                            "impressions_without_eligible_positive": self.no_eligible,
                            "impressions_without_any_positive": self.no_positive,
                            "eligible_positive_coverage": self.eligible_total / self.positive_total if self.positive_total else None,
                            "micro_recall_eligible": t["hits"] / self.eligible_total if self.eligible_total else None,
                            "macro_recall_eligible": t["macro_eligible_sum"] / (self.impressions - self.no_eligible) if self.impressions > self.no_eligible else None,
                            "micro_recall_all": t["hits"] / self.positive_total if self.positive_total else None,
                            "macro_recall_all": t["macro_all_sum"] / (self.impressions - self.no_positive) if self.impressions > self.no_positive else None,
                            "catalogue_retrieved": len(unique),
                            "catalogue_coverage": len(unique) / len(self.eligible) if self.eligible else 0,
                            "long_tail_unique_retrieved": len(unique & self.tail_ids),
                            "long_tail_slot_fraction": t["tail_slots"] / t["slots"] if t["slots"] else 0,
                            "top_1pct_exposure_slot_fraction": t["head_slots"] / t["slots"] if t["slots"] else 0,
                            "long_tail_positive_hits": int(t["tail_hits"]),
                            "latency_p50_ms": float(np.percentile(self.latencies_ms, 50)),
                            "latency_p95_ms": float(np.percentile(self.latencies_ms, 95))})
        return results


def evaluate_retrieval(path: Path, model, *, ks=KS, tail_ids=frozenset(), head_ids=frozenset(), observer=None) -> dict:
    acc = RetrievalAccumulator(model.eligible, ks, tail_ids=tail_ids, head_ids=head_ids, observer=observer)
    for batch in pq.ParquetFile(path).iter_batches(batch_size=2_000, columns=["history", "candidate_ids", "labels"]):
        histories, candidates, labels = (batch.column(i).to_pylist() for i in range(3))
        if hasattr(model, "recommend_batch"):
            recommendations, latencies = model.recommend_batch(histories, acc.ks[-1])
            if len(recommendations) != len(histories) or len(latencies) != len(histories):
                raise ValueError("batch recommender returned wrong number of results")
        else:
            recommendations, latencies = [], []
            for history in histories:
                start = perf_counter_ns()
                recommendations.append(model.recommend_ids(history, acc.ks[-1]))
                latencies.append((perf_counter_ns() - start) / 1_000_000)
        for history, ids, y, rec, latency in zip(histories, candidates, labels, recommendations, latencies):
            acc.add(history, ids, y, rec, latency)
    scope = f"top-{acc.ks[-1]} recommendation IDs only, warm in-memory model; excludes artifact loading and title lookup"
    if hasattr(model, "recommend_batch"):
        scope += "; batched compute time divided by batch size"
    return {"rows": acc.finish(), "latency_scope": scope}


def evaluate_retrieval_many(path: Path, models: dict, recommender, *, ks=KS,
                            tail_ids=frozenset(), head_ids=frozenset(), observers=None):
    """Evaluate several content scorers on the same validation batches."""
    observers = observers or {}
    acc = {name: RetrievalAccumulator(model.eligible, ks, tail_ids=tail_ids, head_ids=head_ids,
                                      observer=observers.get(name)) for name, model in models.items()}
    for batch in pq.ParquetFile(path).iter_batches(batch_size=2_000, columns=["history", "candidate_ids", "labels"]):
        histories, candidates, labels = (batch.column(i).to_pylist() for i in range(3))
        output = recommender.recommend_many_batch(histories, max(ks), models)
        for name, (recommendations, latencies) in output.items():
            if len(recommendations) != len(histories) or len(latencies) != len(histories):
                raise ValueError("batch recommender returned wrong number of results")
            for history, ids, y, rec, latency in zip(histories, candidates, labels, recommendations, latencies):
                acc[name].add(history, ids, y, rec, latency)
    scope = f"top-{max(ks)} recommendation IDs, shared batched sparse scoring time apportioned across models; excludes artifact loading and title lookup"
    return {name: {"rows": item.finish(), "latency_scope": scope} for name, item in acc.items()}
