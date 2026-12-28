"""Return top-K recommendations from a persisted FAISS index."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from pulserank.faiss_index import FaissArticleIndex, FaissRetriever
from pulserank.popularity import load_eligible
from pulserank.train_two_tower import load_trained_retriever


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", type=Path, default=Path("artifacts/faiss/flat"))
    parser.add_argument("--k", type=int, choices=(10, 50, 100, 200, 500), default=10)
    parser.add_argument("--history", nargs="*", default=[])
    parser.add_argument("--embedding-file", type=Path, help="normalized 64-D float32 .npy user vector; overrides --history")
    parser.add_argument("--ef-search", type=int)
    args = parser.parse_args()
    feature_root = Path("artifacts/two_tower")
    processed = Path("data/processed")
    checkpoint = feature_root / "training/base/best.pt"
    index = FaissArticleIndex.load(args.index, feature_root / "training/base/best_article_embeddings.npy",
                                   feature_root / "article_ids.json", checkpoint,
                                   feature_root / "article_features.npy",
                                   load_eligible(processed / "temporal/article_eligibility.parquet"),
                                   ef_search=args.ef_search)
    if args.embedding_file:
        result = index.search(np.load(args.embedding_file), args.k, excluded=args.history)
        score_type = "cosine_similarity"
    else:
        retriever = load_trained_retriever(checkpoint, feature_root, Path("artifacts/popularity"), processed)
        result = FaissRetriever(index, retriever.model, retriever.index, retriever.fallback).recommend_history(args.history, args.k)
        score_type = "popularity_fallback" if not any(nid in retriever.index for nid in args.history[-retriever.model.config.max_history:]) else "cosine_similarity"
    print(json.dumps({"score_type": score_type, "recommendations": [{"article_id": nid, "score": score} for nid, score in result]}, indent=2))


if __name__ == "__main__":
    main()
