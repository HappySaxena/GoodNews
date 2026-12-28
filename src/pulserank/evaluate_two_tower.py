"""Exact, full temporal-validation evaluation of the frozen Phase 3B checkpoint."""
from __future__ import annotations

import argparse
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
from sklearn.decomposition import PCA

from pulserank.popularity import KS, load_artifact, load_eligible
from pulserank.retrieval_eval import evaluate_retrieval
from pulserank.train_two_tower import load_trained_retriever


class ValidationObserver:
    def __init__(self, retriever, counts):
        self.retriever = retriever
        self.counts = counts
        ordered = sorted(retriever.eligible, key=lambda nid: (counts.get(nid, (0, 0))[0], nid))
        self.tail = frozenset(ordered[:math.floor(.8 * len(ordered))])
        self.head = frozenset(ordered[-math.ceil(.01 * len(ordered)):])
        self.groups = defaultdict(Counter)
        self.examples = {"tower_only": None, "popularity_only": None}
        self.availability = Counter()
        self.fallback = 0

    def __call__(self, history, positive, eligible_positive, recommended):
        bucket = "0" if not history else "1-5" if len(history) <= 5 else "6-20" if len(history) <= 20 else "21+"
        group = self.groups[bucket]
        group["impressions"] += 1
        group["all_positives"] += len(positive)
        group["eligible_positives"] += len(eligible_positive)
        group["tail_eligible_positives"] += len(eligible_positive & self.tail)
        group["head_eligible_positives"] += len(eligible_positive & self.head)
        self.availability["not_eligible_or_excluded"] += len(positive) - len(eligible_positive)
        effective_empty = not any(nid in self.retriever.index for nid in history[-self.retriever.model.config.max_history:])
        self.fallback += effective_empty
        group["fallback_impressions"] += effective_empty
        for k in KS:
            hits = set(recommended[:k]) & eligible_positive
            group[f"hits_{k}"] += len(hits)
            group[f"tail_hits_{k}"] += len(hits & self.tail)
            group[f"head_hits_{k}"] += len(hits & self.head)
        if self.examples["tower_only"] is None or self.examples["popularity_only"] is None:
            pop = self.retriever.fallback.recommend_ids(history, 100)
            tower_hits = set(recommended[:100]) & eligible_positive
            pop_hits = set(pop) & eligible_positive
            key = "tower_only" if tower_hits and not pop_hits else "popularity_only" if pop_hits and not tower_hits else None
            if key and self.examples[key] is None:
                self.examples[key] = {"history_length": len(history),
                                      "eligible_positive_ids": sorted(eligible_positive)[:5],
                                      "tower_hit_ids": sorted(tower_hits), "popularity_hit_ids": sorted(pop_hits),
                                      "tower_top_5": recommended[:5], "popularity_top_5": pop[:5]}

    def summary(self):
        groups = {}
        for bucket in ("0", "1-5", "6-20", "21+"):
            c = self.groups[bucket]
            groups[bucket] = {**dict(c), **{f"micro_eligible_recall_{k}": c[f"hits_{k}"] / c["eligible_positives"] if c["eligible_positives"] else None for k in KS}}
        return {"history_groups": groups, "fallback_impressions": self.fallback,
                "availability": dict(self.availability), "examples": self.examples,
                "tail_definition": "bottom 80% by temporal-train exposure, ID tie break",
                "head_definition": "top 1% by temporal-train exposure, ID tie break"}


def check_artifacts(retriever, checkpoint: Path, feature_root: Path, processed: Path):
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    ids = json.loads((feature_root / "article_ids.json").read_text(encoding="utf-8"))
    copied = json.loads((checkpoint.parent / "article_ids.json").read_text(encoding="utf-8"))
    meta = json.loads((feature_root / "feature_metadata.json").read_text(encoding="utf-8"))
    features = np.load(feature_root / "article_features.npy", mmap_mode="r")
    eligible = load_eligible(processed / "temporal/article_eligibility.parquet")
    saved = np.load(checkpoint.parent / "best_article_embeddings.npy", mmap_mode="r")
    current = retriever.item_embeddings.detach().cpu().numpy()
    if state["epoch"] != state["best_epoch"] or ids != copied or set(ids) != eligible:
        raise ValueError("checkpoint, ID map or fixed eligible catalogue mismatch")
    if features.shape != (len(ids) + 1, meta["combined_dimensions"]) or saved.shape != (len(ids), retriever.model.config.embedding_dim):
        raise ValueError("feature or embedding dimensions mismatch")
    if not np.allclose(saved, current, atol=1e-6) or not np.allclose(np.linalg.norm(current, axis=1), 1, atol=1e-5):
        raise ValueError("saved embeddings mismatch or are not normalized")
    return {"checkpoint_epoch": state["epoch"], "articles": len(ids), "feature_dimensions": features.shape[1],
            "embedding_dimensions": current.shape[1], "id_map_matches": True, "saved_embeddings_match": True,
            "norm_min": float(np.linalg.norm(current, axis=1).min()),
            "norm_max": float(np.linalg.norm(current, axis=1).max())}


def embedding_analysis(retriever, processed: Path, out: Path, *, sample: int = 1000):
    rng = np.random.default_rng(42)
    ids = retriever.article_ids
    vectors = retriever.item_embeddings.detach().cpu().numpy()
    pick = np.sort(rng.choice(len(ids), min(sample, len(ids)), replace=False))
    projected = PCA(n_components=2, random_state=42).fit_transform(vectors[pick])
    news = pq.read_table(processed / "train/news.parquet", columns=["news_id", "category", "title"]).to_pandas()
    category = dict(zip(news.news_id, news.category))
    titles = dict(zip(news.news_id, news.title))
    sample_cats = [category.get(ids[i], "unknown") for i in pick]
    pair = vectors[pick] @ vectors[pick].T
    category_codes = np.asarray(sample_cats)
    upper = np.triu(np.ones(pair.shape, dtype=bool), k=1)
    same = upper & (category_codes[:, None] == category_codes[None, :])
    different = upper & ~same
    top = [name for name, _ in Counter(sample_cats).most_common(8)]
    fig, ax = plt.subplots(figsize=(8, 6))
    for name in top + ["other"]:
        mask = np.array([(c == name if name != "other" else c not in top) for c in sample_cats])
        ax.scatter(projected[mask, 0], projected[mask, 1], s=8, alpha=.55, label=name)
    ax.legend(fontsize=7); ax.set(title="Article embeddings: fixed seed PCA sample", xlabel="PC1", ylabel="PC2")
    fig.tight_layout(); fig.savefig(out / "embedding_pca.png", dpi=140); plt.close(fig)
    neighbors = []
    for i in pick[:5]:
        scores = vectors @ vectors[i]
        scores[i] = -np.inf
        near = np.argsort(-scores, kind="stable")[:5]
        neighbors.append({"article_id": ids[i], "title": titles.get(ids[i], ""), "category": category.get(ids[i]),
                          "neighbors": [{"article_id": ids[j], "title": titles.get(ids[j], ""), "category": category.get(ids[j]), "similarity": float(scores[j])} for j in near]})
    # Sample impression-local exposed positives and negatives; no full similarity matrix.
    positives, negatives = [], []
    device = next(retriever.model.parameters()).device
    with torch.inference_mode():
        for batch in pq.ParquetFile(processed / "temporal/validation/impressions.parquet").iter_batches(batch_size=100, columns=["history", "candidate_ids", "labels"]):
            histories, candidates, labels = (batch.column(i).to_pylist() for i in range(3))
            for history, candidate, y in zip(histories, candidates, labels):
                if len(positives) >= sample and len(negatives) >= sample:
                    break
                recent = history[-retriever.model.config.max_history:]
                mapped = [retriever.index.get(nid, 0) for nid in recent]
                if not any(mapped):
                    continue
                h = torch.tensor([mapped], device=device)
                u = retriever.model.encode_users(h, h.ne(0))[0].cpu().numpy()
                for nid, label in zip(candidate, y):
                    j = retriever.index.get(nid)
                    if j is None or nid in history:
                        continue
                    value = float(u @ vectors[j-1])
                    target = positives if label else negatives
                    if len(target) < sample:
                        target.append(value)
                    if len(positives) >= sample and len(negatives) >= sample:
                        break
            if len(positives) >= sample and len(negatives) >= sample:
                break
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.hist(negatives, bins=35, alpha=.6, label="exposed unclicked", density=True)
    ax.hist(positives, bins=35, alpha=.6, label="clicked", density=True)
    ax.legend(); ax.set(xlabel="User/article cosine similarity", ylabel="Density", title="Validation impression sample")
    fig.tight_layout(); fig.savefig(out / "similarity_distributions.png", dpi=140); plt.close(fig)
    norm = np.linalg.norm(vectors, axis=1)
    return {"sample_seed": 42, "pca_sample": len(pick), "pca_top_categories": top,
            "embedding_norm_min": float(norm.min()), "embedding_norm_max": float(norm.max()),
            "embedding_coordinate_variance_mean": float(vectors.var(axis=0).mean()),
            "sample_same_category_similarity_mean": float(pair[same].mean()),
            "sample_different_category_similarity_mean": float(pair[different].mean()),
            "clicked_similarity_sample": len(positives), "unclicked_similarity_sample": len(negatives),
            "clicked_similarity_mean": float(np.mean(positives)), "unclicked_similarity_mean": float(np.mean(negatives)),
            "nearest_neighbors": neighbors}


def charts(frame: pd.DataFrame, out: Path):
    for column, filename, ylabel in [("micro_recall_all", "recall_all.png", "All-positive micro recall"),
                                     ("micro_recall_eligible", "recall_eligible.png", "Eligible micro recall"),
                                     ("catalogue_coverage", "coverage.png", "Catalogue coverage")]:
        fig, ax = plt.subplots(figsize=(9, 5))
        for name, g in frame.groupby("model", sort=False):
            ax.plot(g.k, g[column], marker="o", label=name)
        ax.set(xlabel="K", ylabel=ylabel); ax.legend(fontsize=7); fig.tight_layout(); fig.savefig(out / filename, dpi=140); plt.close(fig)
    at100 = frame[frame.k == 100]
    fig, ax = plt.subplots(figsize=(7, 5))
    for r in at100.itertuples():
        ax.scatter(r.catalogue_coverage, r.micro_recall_all); ax.annotate(r.model, (r.catalogue_coverage, r.micro_recall_all), fontsize=7)
    ax.set(xlabel="Catalogue coverage @100", ylabel="All-positive micro Recall@100"); fig.tight_layout(); fig.savefig(out / "recall_coverage_tradeoff.png", dpi=140); plt.close(fig)
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.barh(at100.model, at100.latency_p50_ms); ax.set(xlabel="p50 retrieval milliseconds per impression", title="Warm batched latency; measurement methods differ")
    fig.tight_layout(); fig.savefig(out / "latency_comparison.png", dpi=140); plt.close(fig)


def run(processed=Path("data/processed"), feature_root=Path("artifacts/two_tower"), out=Path("reports/neural/evaluation"), batch_size=64):
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(min(4, torch.get_num_threads()))
    checkpoint = feature_root / "training/base/best.pt"
    retriever = load_trained_retriever(checkpoint, feature_root, Path("artifacts/popularity"), processed)
    checks = check_artifacts(retriever, checkpoint, feature_root, processed)
    counts, _ = load_artifact(Path("artifacts/popularity"))
    observer = ValidationObserver(retriever, counts)
    # Control retrieval batching without changing the common metric evaluator.
    original = retriever.recommend_batch
    retriever.recommend_batch = lambda histories, k: original(histories, k, batch_size=batch_size)
    result = evaluate_retrieval(processed / "temporal/validation/impressions.parquet", retriever, ks=KS,
                                tail_ids=observer.tail, head_ids=observer.head, observer=observer)
    rows = pd.DataFrame(result["rows"])
    split = json.loads((processed / "temporal/split_metadata.json").read_text(encoding="utf-8"))
    if len(rows) != len(KS) or int(rows.iloc[0].impressions) != split["splits"]["validation"]["impressions"]:
        raise ValueError("full validation impression count mismatch")
    rows.insert(0, "model", "two_tower")
    rows.to_csv(out / "two_tower_metrics.csv", index=False)
    base = pd.read_csv("reports/content/comparison_metrics.csv")
    base = base[base.model.isin(["text", "category", "weighted_selected", "popularity_clicks", "popularity_exposures", "popularity_smoothed_ctr"])].copy()
    extra_content = pd.read_csv("reports/content/all_content_metrics.csv")
    extra_content = extra_content[extra_content.model.isin(["weighted_0.25", "weighted_0.5"])].copy()
    comparison = pd.concat([base, extra_content, rows], ignore_index=True, sort=False)
    comparison.to_csv(out / "comparison_metrics.csv", index=False)
    charts(comparison, out)
    embed = embedding_analysis(retriever, processed, out)
    analysis = {"artifact_checks": checks, "metric_scope": result["latency_scope"],
                "observer": observer.summary(), "embedding": embed, "reserved_test_evaluated": False}
    (out / "analysis.json").write_text(json.dumps(analysis, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"checks": checks, "metrics": result["rows"], "analysis": observer.summary()}, indent=2))
    return analysis


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--processed", type=Path, default=Path("data/processed"))
    parser.add_argument("--feature-root", type=Path, default=Path("artifacts/two_tower"))
    parser.add_argument("--out", type=Path, default=Path("reports/neural/evaluation"))
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()
    run(args.processed, args.feature_root, args.out, args.batch_size)


if __name__ == "__main__":
    main()
