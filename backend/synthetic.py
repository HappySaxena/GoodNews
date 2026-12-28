"""Fictional, rule-based demonstration; never reads MIND data or model artifacts."""
from __future__ import annotations

from datetime import datetime, timezone


TOPICS = {
    "Science": ["A campus telescope maps a quiet patch of sky", "Students build a garden weather station",
                "A lab tests a reusable water sensor", "A museum opens its mineral collection", "A tiny robot learns to sort seeds"],
    "Culture": ["A neighborhood choir plans a spring concert", "Artists turn an old hall into a gallery",
                "A library hosts a local storytelling night", "A theatre troupe designs paper costumes", "A new mural celebrates shared memories"],
    "Technology": ["A community workshop teaches repair skills", "A small team designs accessible maps",
                   "A school launches a coding club", "Makers prototype a low-cost lamp", "Volunteers digitize local archives"],
    "Environment": ["Residents plant a riverside orchard", "A town trial measures cooler streets",
                    "Gardeners exchange drought-resistant seeds", "A park team restores a walking trail", "Students count birds in a city wetland"],
    "Health": ["A clinic pilots a quiet waiting room", "Neighbors organize a walking group",
               "A school hosts a healthy cooking class", "A community center opens a yoga studio", "Volunteers map accessible routes"],
    "Travel": ["A rail museum adds a night tour", "A village marks a new cycling route",
               "A guide shares a self-led architecture walk", "A ferry terminal unveils public art", "A historic garden opens a new path"],
}


class SyntheticCatalogue:
    def __init__(self):
        self.articles = {}
        for category, titles in TOPICS.items():
            for title in titles:
                nid = f"N{900000 + len(self.articles) + 1}"
                self.articles[nid] = {"article_id": nid, "title": title,
                    "abstract": f"A fictional example about {title.lower()}. Created solely for the GoodNews synthetic demonstration.",
                    "category": category, "subcategory": "Demonstration", "url": None}
        self.categories = sorted(TOPICS)
        self._ordered = sorted(self.articles, key=lambda nid: (self.articles[nid]["title"].casefold(), nid))

    def get(self, article_id):
        return self.articles.get(article_id)

    def search(self, *, query=None, category=None, page=1, page_size=20):
        needle = query.strip().casefold() if query else None
        cat = category.strip().casefold() if category else None
        matches = [self.articles[nid] for nid in self._ordered
                   if (needle is None or needle in self.articles[nid]["title"].casefold())
                   and (cat is None or self.articles[nid]["category"].casefold() == cat)]
        start = (page - 1) * page_size
        return matches[start:start + page_size], len(matches)

    def related(self, article_id, limit=5):
        item = self.get(article_id)
        if item is None:
            return []
        return [self.articles[nid] for nid in self._ordered
                if nid != article_id and self.articles[nid]["category"] == item["category"]][:limit]


class SyntheticPopularity:
    def __init__(self, catalogue):
        self.catalogue = catalogue

    def recommend_ids(self, history, limit):
        return [nid for nid in self.catalogue._ordered if nid not in history][:limit]


class SyntheticService:
    def __init__(self, catalogue):
        self.catalogue = catalogue
        self.retriever = type("SyntheticRetriever", (), {"popularity": SyntheticPopularity(catalogue)})()

    def recommend(self, history, reference, *, feed_size, candidate_count, allocation, preferred_categories):
        del reference, candidate_count, allocation
        history_set = set(history)
        history_categories = {self.catalogue.articles[nid]["category"] for nid in history if nid in self.catalogue.articles}
        preferred = set(preferred_categories) | history_categories
        available = [nid for nid in self.catalogue._ordered if nid not in history_set]
        # Stable round-robin through topic lists provides a varied fictional feed.
        available.sort(key=lambda nid: (0 if self.catalogue.articles[nid]["category"] in preferred else 1,
                                        self.catalogue.articles[nid]["category"], nid))
        buckets = {}
        for nid in available:
            buckets.setdefault(self.catalogue.articles[nid]["category"], []).append(nid)
        ordered = []
        while any(buckets.values()):
            for category in sorted(buckets, key=lambda name: (name not in preferred, name)):
                if buckets[category]:
                    ordered.append(buckets[category].pop(0))
        rows = [{"article_id": nid, "feed_position": index + 1, "selected_by": "synthetic_rule",
                 "source_flags": {"synthetic": True}} for index, nid in enumerate(ordered[:feed_size])]
        return rows, {"unfilled_slots": max(0, feed_size - len(rows))}


def load_synthetic():
    catalogue = SyntheticCatalogue()
    analytics = {"retrieval_metrics": [], "ranking_comparisons": [], "reranking_tradeoffs": [],
        "ablation_results": [], "retrieval_validation_vs_test": [], "ranking_validation_vs_test": [],
        "reranking_validation_vs_test": [], "validation_mmr_tradeoffs": [], "faiss_latency": [],
        "faiss_ann_overlap": [], "faiss_index_memory": {}, "measured_latency": {}, "dataset": {},
        "local_api_benchmark": None}
    return SyntheticService(catalogue), catalogue, datetime.now(timezone.utc), analytics, \
        {"model": "synthetic-rules-v1", "index": "synthetic-catalogue-v1"}
