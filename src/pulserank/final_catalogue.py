"""Frozen test-eligible article transforms and FlatIP index for Phase 7."""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import torch
from scipy import sparse
from sklearn.preprocessing import normalize

from pulserank.content import ArticleFeatures, ContentModel
from pulserank.faiss_index import FaissArticleIndex, FaissRetriever, sha256
from pulserank.multisource import MultiSourceRetriever
from pulserank.popularity import PopularityModel, load_artifact, load_eligible, load_titles
from pulserank.ranking_features import ArticleStore
from pulserank.two_tower import TowerConfig, TwoTowerModel

ROOT = Path("artifacts/final/test_catalogue")
FEATURE_ROOT = Path("artifacts/two_tower")
CHECKPOINT = FEATURE_ROOT / "training/base/best.pt"


def prepare(root=ROOT):
    import faiss
    eligible = load_eligible(Path("data/processed/temporal/article_eligibility.parquet"), "eligible_test")
    store = ArticleStore.load(Path("artifacts/content"), Path("data/processed/train/news.parquet"))
    if set(store.ids) != eligible:
        raise ValueError("test eligibility has unsupported or missing article metadata")
    original_ids = json.loads((FEATURE_ROOT / "article_ids.json").read_text())
    if store.ids[:len(original_ids)] != original_ids:
        raise ValueError("frozen article feature order changed")
    old_features = np.load(FEATURE_ROOT / "article_features.npy")
    svd = joblib.load(FEATURE_ROOT / "text_svd.joblib")
    text = normalize(svd.transform(store.text[len(original_ids)+1:]).astype(np.float32), norm="l2")
    extra_features = np.concatenate((text, store.category_matrix[len(original_ids)+1:].toarray().astype(np.float32)), axis=1)
    full_features = np.ascontiguousarray(np.vstack((old_features, extra_features)), dtype=np.float32)
    if full_features.shape != (len(eligible)+1, old_features.shape[1]) or not np.all(full_features[0] == 0):
        raise ValueError("test article feature matrix differs")
    checkpoint = torch.load(CHECKPOINT, map_location="cpu", weights_only=False)
    cfg = checkpoint["config"]
    tower = TowerConfig(embedding_dim=cfg["embedding_dim"], item_hidden_dim=cfg["item_hidden_dim"],
                        user_hidden_dim=cfg["user_hidden_dim"], dropout=cfg["dropout"],
                        temperature=cfg["temperature"], max_history=cfg["max_history"])
    model = TwoTowerModel(torch.from_numpy(full_features), tower)
    state = dict(checkpoint["model"])
    for name in ("item_tower.lookup.weight", "user_tower.item_tower.lookup.weight"):
        state[name] = torch.from_numpy(full_features)
    model.load_state_dict(state)
    model.eval()
    torch.set_num_threads(min(4, torch.get_num_threads()))
    embeddings = []
    with torch.inference_mode():
        for first in range(1, len(eligible)+1, 1024):
            indices = torch.arange(first, min(first+1024, len(eligible)+1))
            embeddings.append(model.encode_items(indices).cpu().numpy().astype(np.float32))
    vectors = np.ascontiguousarray(np.vstack(embeddings), dtype=np.float32)
    cached = np.load(FEATURE_ROOT / "training/base/best_article_embeddings.npy")
    maximum_difference = float(np.max(np.abs(vectors[:len(original_ids)]-cached)))
    if maximum_difference > 1e-6 or not np.allclose(np.linalg.norm(vectors, axis=1), 1, atol=1e-5):
        raise ValueError("frozen tower embedding consistency failed")
    root.mkdir(parents=True, exist_ok=True)
    np.save(root / "article_features.npy", full_features)
    np.save(root / "article_embeddings.npy", vectors)
    (root / "article_ids.json").write_text(json.dumps(store.ids)+"\n", encoding="utf-8")
    index = faiss.IndexFlatIP(64)
    index.add(vectors)
    faiss.write_index(index, str(root / "index.faiss"))
    meta = {"eligible_articles": len(eligible), "original_fitted_articles": len(original_ids),
            "newly_transformed_articles": len(eligible)-len(original_ids),
            "unsupported_articles": 0, "frozen_embedding_max_absolute_difference": maximum_difference,
            "index_kind": "FlatIP", "kind": "flat", "index_dimension": 64,
            "checkpoint_sha256": sha256(CHECKPOINT), "svd_sha256": sha256(FEATURE_ROOT / "text_svd.joblib"),
            "index_bytes": (root / "index.faiss").stat().st_size,
            "embeddings_bytes": (root / "article_embeddings.npy").stat().st_size,
            "article_features_bytes": (root / "article_features.npy").stat().st_size}
    (root / "metadata.json").write_text(json.dumps(meta, indent=2)+"\n", encoding="utf-8")
    return meta


def load_components(root=ROOT, project_root=Path(".")):
    import faiss
    project_root = Path(project_root).resolve()
    root = project_root / root
    if not (root / "metadata.json").exists():
        raise FileNotFoundError(f"prepared frozen test catalogue is missing: {root}")
    ids = json.loads((root / "article_ids.json").read_text())
    eligible = load_eligible(project_root / "data/processed/temporal/article_eligibility.parquet", "eligible_test")
    if set(ids) != eligible:
        raise ValueError("test article ID mapping differs")
    counts, ctr = load_artifact(project_root / "artifacts/popularity")
    pop = PopularityModel("smoothed_ctr", counts, ctr, eligible,
                          load_titles(project_root / "data/processed/train/news.parquet"), 100.)
    store = ArticleStore.load(project_root / "artifacts/content", project_root / "data/processed/train/news.parquet")
    content_features = ArticleFeatures(ids, {nid: store.info[nid].title for nid in ids},
        {nid: store.info[nid].category for nid in ids}, {nid: store.info[nid].subcategory for nid in ids},
        frozenset(nid for nid in ids if not store.info[nid].abstract),
        store.text[1:].tocsr(), store.category_matrix[1:].tocsr(), store.vectorizer, store.encoder)
    content = ContentModel(content_features, pop, "weighted", .75)
    features = np.load(root / "article_features.npy", mmap_mode="r")
    state = torch.load(project_root / CHECKPOINT, map_location="cpu", weights_only=False)
    cfg = state["config"]
    tower = TowerConfig(embedding_dim=cfg["embedding_dim"], item_hidden_dim=cfg["item_hidden_dim"],
                        user_hidden_dim=cfg["user_hidden_dim"], dropout=cfg["dropout"],
                        temperature=cfg["temperature"], max_history=cfg["max_history"])
    model = TwoTowerModel(torch.from_numpy(np.asarray(features).copy()), tower)
    weights = dict(state["model"])
    for name in ("item_tower.lookup.weight", "user_tower.item_tower.lookup.weight"):
        weights[name] = torch.from_numpy(np.asarray(features).copy())
    model.load_state_dict(weights); model.eval()
    index = faiss.read_index(str(root / "index.faiss"))
    if index.ntotal != len(ids) or index.d != 64:
        raise ValueError("test FlatIP index differs")
    meta = json.loads((root / "metadata.json").read_text())
    meta["kind"] = "flat"
    wrapped = FaissArticleIndex(index, ids, meta)
    neural = FaissRetriever(wrapped, model, {nid: i+1 for i, nid in enumerate(ids)}, pop)
    multi = MultiSourceRetriever(pop, content, neural)
    return multi, store
