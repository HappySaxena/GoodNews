import json
from types import SimpleNamespace

import numpy as np
import pytest

faiss = pytest.importorskip("faiss")

from pulserank.faiss_index import FaissArticleIndex, FaissRetriever, IndexConfig, build_index, validate_embeddings
from pulserank.popularity import PopularityModel


def fixture_artifacts(tmp_path):
    rng = np.random.default_rng(11)
    vectors = rng.normal(size=(30, 64)).astype(np.float32)
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    vectors[1] = vectors[0]
    ids = [f"N{i:02d}" for i in range(30)]
    embeddings = tmp_path / "embeddings.npy"
    ids_path = tmp_path / "ids.json"
    checkpoint = tmp_path / "best.pt"
    features = tmp_path / "features.npy"
    np.save(embeddings, vectors)
    np.save(features, np.zeros((31, 2), dtype=np.float32))
    ids_path.write_text(json.dumps(ids), encoding="utf-8")
    checkpoint.write_bytes(b"synthetic checkpoint fingerprint")
    return vectors, ids, embeddings, ids_path, checkpoint, features


def test_flat_serialization_filtering_ties_and_scores(tmp_path):
    vectors, ids, embeddings, ids_path, checkpoint, features = fixture_artifacts(tmp_path)
    output = tmp_path / "flat"
    meta = build_index(embeddings, ids_path, frozenset(ids), checkpoint, features, output, IndexConfig())
    loaded = FaissArticleIndex.load(output, embeddings, ids_path, checkpoint, features, frozenset(ids))
    assert meta["ntotal"] == 30 and loaded.index.d == 64
    first = loaded.search(vectors[0], 10)
    assert [nid for nid, _ in first[:2]] == ["N00", "N01"]
    assert all(abs(score - float(vectors[ids.index(nid)] @ vectors[0])) < 1e-5 for nid, score in first)
    filtered = loaded.search(vectors[0], 10, excluded={"N00", "N01"}, overfetch=0)
    assert len(filtered) == 10 and not {nid for nid, _ in filtered} & {"N00", "N01"}
    assert filtered == loaded.search(vectors[0], 10, excluded={"N00", "N01"}, overfetch=0)


def test_hnsw_and_incompatible_embedding_rejected(tmp_path):
    vectors, ids, embeddings, ids_path, checkpoint, features = fixture_artifacts(tmp_path)
    output = tmp_path / "hnsw"
    build_index(embeddings, ids_path, frozenset(ids), checkpoint, features, output,
                IndexConfig("hnsw", m=8, ef_construction=40, ef_search=16))
    loaded = FaissArticleIndex.load(output, embeddings, ids_path, checkpoint, features, frozenset(ids), ef_search=32)
    assert loaded.index.hnsw.efSearch == 32
    assert len(loaded.search(vectors[0], 10)) == 10
    assert loaded.search(vectors[0], 10) == loaded.search(vectors[0], 10)
    changed = vectors.copy()
    changed[2] = changed[3]
    np.save(embeddings, changed)
    with pytest.raises(ValueError, match="embeddings_sha256"):
        FaissArticleIndex.load(output, embeddings, ids_path, checkpoint, features, frozenset(ids))
    np.save(embeddings, vectors)
    checkpoint.write_bytes(b"another checkpoint")
    with pytest.raises(ValueError, match="checkpoint_sha256"):
        FaissArticleIndex.load(output, embeddings, ids_path, checkpoint, features, frozenset(ids))


def test_validation_rejects_bad_vectors(tmp_path):
    vectors, ids, *_ = fixture_artifacts(tmp_path)
    with pytest.raises(ValueError, match="float32"):
        validate_embeddings(vectors.astype(np.float64), ids, frozenset(ids))
    bad = vectors.copy(); bad[0, 0] = np.nan
    with pytest.raises(ValueError, match="nonfinite"):
        validate_embeddings(bad, ids, frozenset(ids))
    with pytest.raises(ValueError, match="ID map"):
        validate_embeddings(vectors, ids, frozenset(ids[:-1]))


def test_corrupt_serialized_index_rejected(tmp_path):
    vectors, ids, embeddings, ids_path, checkpoint, features = fixture_artifacts(tmp_path)
    output = tmp_path / "flat"
    build_index(embeddings, ids_path, frozenset(ids), checkpoint, features, output, IndexConfig())
    with (output / "index.faiss").open("ab") as stream:
        stream.write(b"corruption")
    with pytest.raises(ValueError, match="serialized bytes"):
        FaissArticleIndex.load(output, embeddings, ids_path, checkpoint, features, frozenset(ids))


def test_empty_history_uses_shared_popularity_fallback(tmp_path):
    vectors, ids, embeddings, ids_path, checkpoint, features = fixture_artifacts(tmp_path)
    output = tmp_path / "flat"
    build_index(embeddings, ids_path, frozenset(ids), checkpoint, features, output, IndexConfig())
    index = FaissArticleIndex.load(output, embeddings, ids_path, checkpoint, features, frozenset(ids))
    fallback = PopularityModel("clicks", {"N00": (1, 1)}, .1, frozenset(ids), {})
    retriever = FaissRetriever(index, SimpleNamespace(config=SimpleNamespace(max_history=50)), {}, fallback)
    assert retriever.recommend_history([], 10) == [(nid, fallback.score(nid)) for nid in fallback.recommend_ids([], 10)]
