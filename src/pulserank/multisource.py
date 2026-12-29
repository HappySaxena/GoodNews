"""Deterministic quota-based candidate retrieval from frozen Phase 2/3/4 sources."""
from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path

from pulserank.content import ArticleFeatures, ContentModel
from pulserank.faiss_index import FaissArticleIndex, FaissRetriever
from pulserank.popularity import KS, PopularityModel, load_artifact, load_eligible, load_titles

SOURCES = ("popularity", "content", "neural")
ALLOCATIONS = {
    "pop100": (100, 0, 0),
    "pop80_content10_neural10": (80, 10, 10),
    "pop70_content20_neural10": (70, 20, 10),
    "pop50_content30_neural20": (50, 30, 20),
    "pop34_content33_neural33": (34, 33, 33),
}
SOURCE_VERSION = "phase4b-v1"


@dataclass(frozen=True)
class SourceHit:
    article_id: str
    score: float
    score_type: str


def allocate_quotas(k: int, percentages: tuple[int, int, int]) -> dict[str, int]:
    if k not in (100, 200, 500) or len(percentages) != 3 or any(p < 0 for p in percentages) or not math.isclose(sum(percentages), 100, abs_tol=1e-9):
        raise ValueError("K must be 100, 200 or 500 and percentages must sum to 100")
    raw = [k * p / 100 for p in percentages]
    quotas = [int(value) for value in raw]
    remainder = k - sum(quotas)
    order = sorted(range(3), key=lambda i: (-(raw[i] - quotas[i]), i))
    for i in order[:remainder]:
        quotas[i] += 1
    return dict(zip(SOURCES, quotas))


class MultiSourceRetriever:
    def __init__(self, popularity: PopularityModel, content: ContentModel, neural: FaissRetriever):
        if popularity.eligible != content.eligible or popularity.eligible != neural.eligible:
            raise ValueError("source catalogues differ")
        self.popularity, self.content, self.neural = popularity, content, neural
        self.eligible = popularity.eligible
        self.titles = content.features.titles
        self.categories = content.features.categories
        self.subcategories = content.features.subcategories

    def source_lists(self, history: list[str], maximum: int = 500) -> dict[str, list[SourceHit]]:
        if maximum not in KS:
            raise ValueError("unsupported source-list length")
        pop = [SourceHit(nid, self.popularity.score(nid), "smoothed_ctr")
               for nid in self.popularity.recommend_ids(history, maximum)]
        content = [SourceHit(row["article_id"], row["score"],
                             "popularity_fallback" if row["fallback"] else "weighted_content_similarity")
                   for row in self.content.recommend(history, maximum)]
        neural_fallback = not any(nid in self.neural.article_lookup for nid in history[-self.neural.model.config.max_history:])
        neural = [SourceHit(nid, score, "popularity_fallback" if neural_fallback else "cosine_similarity")
                  for nid, score in self.neural.recommend_history(history, maximum)]
        return {"popularity": pop, "content": content, "neural": neural}

    def prepare_ranked(self, history: list[str], ranked: dict[str, list[SourceHit]]):
        excluded = set(history)
        cleaned = {}
        invalid = 0
        for source in SOURCES:
            seen = set()
            entries = []
            for hit in ranked[source]:
                if hit.article_id not in self.eligible or hit.article_id in excluded or hit.article_id in seen:
                    invalid += 1
                    continue
                seen.add(hit.article_id)
                entries.append(hit)
            cleaned[source] = entries
        return cleaned, invalid

    def merge(self, history: list[str], ranked: dict[str, list[SourceHit]], k: int,
              percentages: tuple[int, int, int], *, details: bool = True, prepared=None):
        quotas = allocate_quotas(k, percentages)
        cleaned, invalid = prepared if prepared is not None else self.prepare_ranked(history, ranked)
        membership = {}
        if details:
            for source in SOURCES:
                for rank, hit in enumerate(cleaned[source], 1):
                    info = membership.setdefault(hit.article_id, {"source_ranks": {}, "source_scores": {}, "source_score_types": {}})
                    info["source_ranks"][source] = rank
                    info["source_scores"][source] = hit.score
                    info["source_score_types"][source] = hit.score_type
        chosen, chosen_ids = [], set()
        selected_by = {}
        raw = sum(min(quotas[source], len(cleaned[source])) for source in SOURCES)
        quota_sets = {source: {hit.article_id for hit in cleaned[source][:quotas[source]]} for source in SOURCES}
        initial_unique = len(set().union(*quota_sets.values()))
        for source in SOURCES:
            for hit in cleaned[source][:quotas[source]]:
                if hit.article_id not in chosen_ids:
                    chosen.append(hit.article_id)
                    chosen_ids.add(hit.article_id)
                    selected_by[hit.article_id] = source
        backfill = {source: 0 for source in SOURCES}
        pointers = {source: min(quotas[source], len(cleaned[source])) for source in SOURCES}
        while len(chosen) < k:
            progress = False
            for source in SOURCES:
                entries = cleaned[source]
                while pointers[source] < len(entries):
                    hit = entries[pointers[source]]
                    pointers[source] += 1
                    if hit.article_id not in chosen_ids:
                        chosen.append(hit.article_id)
                        chosen_ids.add(hit.article_id)
                        selected_by[hit.article_id] = source
                        backfill[source] += 1
                        progress = True
                        break
                if len(chosen) == k:
                    break
            if not progress:
                break
        candidates = []
        if details:
            for nid in chosen:
                info = membership[nid]
                candidates.append({"article_id": nid, "title": self.titles.get(nid, ""),
                                   "category": self.categories.get(nid, ""),
                                   "subcategory": self.subcategories.get(nid, ""),
                                   "source_flags": {source: source in info["source_ranks"] for source in SOURCES},
                                   **info, "source_count": len(info["source_ranks"]),
                                   "selected_by": selected_by[nid]})
        else:
            candidates = chosen
        pair_overlap = {f"{a}_{b}": len(quota_sets[a] & quota_sets[b]) for a, b in
                        (("popularity", "content"), ("popularity", "neural"), ("content", "neural"))}
        diagnostics = {"quotas": quotas, "raw_quota_candidates": raw,
                       "duplicate_quota_candidates": raw - initial_unique,
                       "duplicate_rate": (raw - initial_unique) / raw if raw else 0.0,
                       "source_overlap": pair_overlap, "backfill_by_source": backfill,
                       "unfilled_slots": k - len(candidates), "invalid_source_items_removed": invalid,
                       "quota_sets": quota_sets}
        return candidates, diagnostics

    def recommend(self, history: list[str], k: int, allocation: tuple[int, int, int]):
        return self.merge(history, self.source_lists(history), k, allocation)


def load_selected(processed=Path("data/processed"), artifacts=Path("artifacts")) -> MultiSourceRetriever:
    eligible = load_eligible(processed / "temporal/article_eligibility.parquet")
    pop_selection = json.loads(Path("reports/baselines/selection.json").read_text(encoding="utf-8"))
    content_selection = json.loads(Path("reports/content/selection.json").read_text(encoding="utf-8"))
    faiss_selection = json.loads(Path("reports/faiss/summary.json").read_text(encoding="utf-8"))
    if pop_selection["selected_strategy"] != "smoothed_ctr" or content_selection["selected_weight"] != .75 or faiss_selection["selected_index"] != "flat":
        raise ValueError("selected source versions differ from Phase 4B configuration")
    counts, ctr = load_artifact(artifacts / "popularity")
    popularity = PopularityModel("smoothed_ctr", counts, ctr, eligible,
                                 load_titles(processed / "train/news.parquet"), pop_selection["selected_alpha"])
    content = ContentModel(ArticleFeatures.load(artifacts / "content"), popularity, "weighted", .75)
    root = artifacts / "two_tower"
    checkpoint = root / "training/base/best.pt"
    from pulserank.train_two_tower import load_trained_retriever

    neural_base = load_trained_retriever(checkpoint, root, artifacts / "popularity", processed)
    index = FaissArticleIndex.load(artifacts / "faiss/flat", root / "training/base/best_article_embeddings.npy",
                                   root / "article_ids.json", checkpoint, root / "article_features.npy", eligible)
    neural = FaissRetriever(index, neural_base.model, neural_base.index, popularity)
    return MultiSourceRetriever(popularity, content, neural)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--k", type=int, choices=(100, 200, 500), default=100)
    parser.add_argument("--allocation", choices=tuple(ALLOCATIONS), default="pop100")
    parser.add_argument("--history", nargs="*", default=[])
    args = parser.parse_args()
    retriever = load_selected()
    candidates, diagnostics = retriever.recommend(args.history, args.k, ALLOCATIONS[args.allocation])
    diagnostics.pop("quota_sets")
    print(json.dumps({"candidates": candidates, "diagnostics": diagnostics}, indent=2))


if __name__ == "__main__":
    main()
