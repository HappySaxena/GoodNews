"""Persisted CPU FAISS indexes for frozen, validation-eligible article embeddings."""
from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from pulserank.popularity import KS


def _faiss():
    try:
        import faiss
    except ImportError as exc:
        raise RuntimeError("Install the optional 'faiss' extra: pip install faiss-cpu") from exc
    return faiss


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_embeddings(embeddings: np.ndarray, ids: list[str], eligible: frozenset[str]):
    if embeddings.ndim != 2 or embeddings.shape != (len(ids), 64):
        raise ValueError("expected one 64-D embedding per article ID")
    if embeddings.dtype != np.float32 or not embeddings.flags.c_contiguous:
        raise ValueError("article embeddings must be contiguous float32")
    if len(set(ids)) != len(ids) or set(ids) != eligible:
        raise ValueError("article ID map differs from fixed validation eligibility")
    if not np.isfinite(embeddings).all():
        raise ValueError("nonfinite article embeddings")
    if not np.allclose(np.linalg.norm(embeddings, axis=1), 1, atol=1e-5):
        raise ValueError("article embeddings must be L2 normalized")


@dataclass(frozen=True)
class IndexConfig:
    kind: str = "flat"
    m: int = 16
    ef_construction: int = 100
    ef_search: int = 600

    def __post_init__(self):
        if self.kind not in {"flat", "hnsw"} or min(self.m, self.ef_construction, self.ef_search) < 1:
            raise ValueError("invalid FAISS index configuration")


def build_index(embeddings_path: Path, ids_path: Path, eligible: frozenset[str], checkpoint: Path,
                features_path: Path, output: Path, config: IndexConfig):
    faiss = _faiss()
    ids = json.loads(ids_path.read_text(encoding="utf-8"))
    vectors = np.ascontiguousarray(np.load(embeddings_path))
    validate_embeddings(vectors, ids, eligible)
    if config.kind == "flat":
        index = faiss.IndexFlatIP(vectors.shape[1])
    else:
        index = faiss.IndexHNSWFlat(vectors.shape[1], config.m, faiss.METRIC_INNER_PRODUCT)
        index.hnsw.efConstruction = config.ef_construction
        index.hnsw.efSearch = config.ef_search
    start = perf_counter()
    index.add(vectors)
    construction_seconds = perf_counter() - start
    output.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(output / "index.faiss"))
    (output / "article_ids.json").write_text(json.dumps(ids) + "\n", encoding="utf-8")
    meta = {"kind": config.kind, "dimension": vectors.shape[1], "ntotal": index.ntotal,
            "metric": "inner_product_on_unit_vectors", "m": config.m if config.kind == "hnsw" else None,
            "ef_construction": config.ef_construction if config.kind == "hnsw" else None,
            "ef_search": config.ef_search if config.kind == "hnsw" else None,
            "construction_seconds": construction_seconds, "index_bytes": (output / "index.faiss").stat().st_size,
            "index_sha256": sha256(output / "index.faiss"),
            "embedding_bytes": vectors.nbytes, "checkpoint_sha256": sha256(checkpoint),
            "features_sha256": sha256(features_path), "embeddings_sha256": sha256(embeddings_path),
            "ids_sha256": sha256(ids_path), "faiss_version": faiss.__version__}
    (output / "metadata.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return meta


class FaissArticleIndex:
    def __init__(self, index, ids: list[str], meta: dict):
        self.index, self.ids, self.meta = index, ids, meta
        self.eligible = frozenset(ids)

    @classmethod
    def load(cls, path: Path, embeddings_path: Path, ids_path: Path, checkpoint: Path,
             features_path: Path, eligible: frozenset[str], *, ef_search: int | None = None):
        faiss = _faiss()
        meta = json.loads((path / "metadata.json").read_text(encoding="utf-8"))
        expected = {"checkpoint_sha256": checkpoint, "features_sha256": features_path,
                    "embeddings_sha256": embeddings_path, "ids_sha256": ids_path}
        for key, source in expected.items():
            if sha256(source) != meta[key]:
                raise ValueError(f"incompatible index: {key} differs")
        if sha256(path / "index.faiss") != meta["index_sha256"]:
            raise ValueError("incompatible index: serialized bytes differ")
        ids = json.loads((path / "article_ids.json").read_text(encoding="utf-8"))
        if ids != json.loads(ids_path.read_text(encoding="utf-8")) or set(ids) != eligible:
            raise ValueError("incompatible article ID mapping or eligibility")
        index = faiss.read_index(str(path / "index.faiss"))
        if index.ntotal != meta["ntotal"] or index.d != meta["dimension"] or index.metric_type != faiss.METRIC_INNER_PRODUCT:
            raise ValueError("corrupt or incompatible FAISS index")
        if ((meta["kind"] == "flat" and not isinstance(index, faiss.IndexFlatIP)) or
                (meta["kind"] == "hnsw" and not isinstance(index, faiss.IndexHNSWFlat))):
            raise ValueError("FAISS index kind differs from metadata")
        if meta["kind"] == "hnsw":
            index.hnsw.efSearch = ef_search or meta["ef_search"]
        return cls(index, ids, meta)

    def search(self, user_embedding: np.ndarray, k: int, *, excluded=(), overfetch: int = 32):
        """Search eligible IDs, filling exclusions by adaptive over-fetching."""
        if k not in KS or overfetch < 0:
            raise ValueError("unsupported K or overfetch")
        query = np.asarray(user_embedding, dtype=np.float32)
        if query.shape != (self.index.d,) or not np.isfinite(query).all():
            raise ValueError("user embedding shape or values invalid")
        if not np.isclose(np.linalg.norm(query), 1, atol=1e-4):
            raise ValueError("user embedding must be normalized")
        excluded = set(excluded)
        wanted = min(k, len(self.ids) - len(excluded & self.eligible))
        if wanted <= 0:
            return []
        n = min(len(self.ids), max(k + overfetch, k + len(excluded & self.eligible)))
        while True:
            if self.meta["kind"] == "hnsw" and self.index.hnsw.efSearch < n:
                # Some FAISS builds return fewer than K when efSearch < requested neighbors.
                self.index.hnsw.efSearch = n
            scores, positions = self.index.search(np.ascontiguousarray(query[None, :]), n)
            found = [(self.ids[int(i)], float(score)) for i, score in zip(positions[0], scores[0])
                     if i >= 0 and self.ids[int(i)] not in excluded]
            # A stable article-ID tie break makes repeated searches deterministic.
            found.sort(key=lambda row: (-row[1], row[0]))
            unique = list(dict.fromkeys(nid for nid, _ in found))
            need_more = len(unique) < wanted
            if self.meta["kind"] == "flat" and len(unique) >= wanted and n < len(self.ids):
                # Fetch all boundary ties; FAISS may return an arbitrary subset at n.
                need_more = scores[0, -1] == found[wanted - 1][1]
            if not need_more or n == len(self.ids):
                if len(unique) < wanted:
                    raise RuntimeError("FAISS search could not fill K after filtering")
                return found[:wanted]
            n = min(len(self.ids), max(n + 1, n * 2))


class FaissRetriever:
    def __init__(self, article_index: FaissArticleIndex, model, article_lookup: dict[str, int], fallback):
        if article_index.eligible != fallback.eligible:
            raise ValueError("FAISS and popularity eligibility differ")
        self.article_index, self.model, self.article_lookup, self.fallback = article_index, model, article_lookup, fallback
        self.eligible = article_index.eligible

    @torch.inference_mode()
    def recommend_history(self, history: list[str], k: int):
        recent = [self.article_lookup.get(nid, 0) for nid in history[-self.model.config.max_history:]]
        if not any(recent):
            return [(nid, self.fallback.score(nid)) for nid in self.fallback.recommend_ids(history, k)]
        device = next(self.model.parameters()).device
        values = torch.tensor([recent], dtype=torch.long, device=device)
        user = self.model.encode_users(values, values.ne(0))[0].cpu().numpy()
        return self.article_index.search(user, k, excluded=history)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kind", choices=("flat", "hnsw"), default="flat")
    parser.add_argument("--m", type=int, default=16)
    parser.add_argument("--ef-construction", type=int, default=100)
    parser.add_argument("--ef-search", type=int, default=600)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    from pulserank.popularity import load_eligible
    from pulserank.evaluate_two_tower import check_artifacts
    from pulserank.train_two_tower import load_trained_retriever
    root = Path("artifacts/two_tower")
    processed = Path("data/processed")
    checkpoint = root / "training/base/best.pt"
    retriever = load_trained_retriever(checkpoint, root, Path("artifacts/popularity"), processed)
    check_artifacts(retriever, checkpoint, root, processed)
    config = IndexConfig(args.kind, args.m, args.ef_construction, args.ef_search)
    output = args.output or Path("artifacts/faiss") / args.kind
    meta = build_index(root / "training/base/best_article_embeddings.npy", root / "article_ids.json",
                       load_eligible(processed / "temporal/article_eligibility.parquet"),
                       checkpoint, root / "article_features.npy", output, config)
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
