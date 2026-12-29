from pulserank.multisource import MultiSourceRetriever, SourceHit, allocate_quotas


def synthetic_retriever():
    retriever = MultiSourceRetriever.__new__(MultiSourceRetriever)
    retriever.eligible = frozenset(f"N{i:03d}" for i in range(600))
    retriever.titles = {nid: nid for nid in retriever.eligible}
    retriever.categories = {nid: "news" for nid in retriever.eligible}
    retriever.subcategories = {nid: "local" for nid in retriever.eligible}
    return retriever


def hits(start, count=500, score_type="similarity"):
    return [SourceHit(f"N{i:03d}", float(count - j), score_type) for j, i in enumerate(range(start, start + count))]


def test_quota_rounding_and_validation():
    assert allocate_quotas(100, (34, 33, 33)) == {"popularity": 34, "content": 33, "neural": 33}
    assert allocate_quotas(200, (34, 33, 33)) == {"popularity": 68, "content": 66, "neural": 66}
    assert allocate_quotas(500, (34, 33, 33)) == {"popularity": 170, "content": 165, "neural": 165}
    assert allocate_quotas(200, (33.3, 33.3, 33.4)) == {"popularity": 67, "content": 66, "neural": 67}
    try:
        allocate_quotas(100, (50, 30, 10))
    except ValueError:
        pass
    else:
        raise AssertionError("invalid allocation accepted")


def test_merge_dedup_exclusion_backfill_and_attribution():
    retriever = synthetic_retriever()
    ranked = {"popularity": hits(0), "content": hits(20), "neural": hits(40)}
    candidates, info = retriever.merge(["N000"], ranked, 100, (50, 30, 20))
    ids = [item["article_id"] for item in candidates]
    assert len(ids) == 100 == len(set(ids))
    assert "N000" not in ids
    assert info["duplicate_quota_candidates"] > 0
    assert sum(info["backfill_by_source"].values()) > 0
    assert info["unfilled_slots"] == 0
    overlapping = next(item for item in candidates if item["source_count"] == 3)
    assert overlapping["source_flags"] == {"popularity": True, "content": True, "neural": True}
    assert set(overlapping["source_scores"]) == {"popularity", "content", "neural"}
    assert all(item["title"] == item["article_id"] for item in candidates)
    again, _ = retriever.merge(["N000"], ranked, 100, (50, 30, 20))
    assert candidates == again


def test_shortfall_and_invalid_source_items_reported():
    retriever = synthetic_retriever()
    ranked = {"popularity": [SourceHit("N000", 1, "ctr"), SourceHit("N000", 1, "ctr")],
              "content": [SourceHit("N001", .5, "similarity")],
              "neural": [SourceHit("bad", .5, "similarity")]}
    candidates, info = retriever.merge(["N001"], ranked, 100, (34, 33, 33))
    assert [item["article_id"] for item in candidates] == ["N000"]
    assert info["unfilled_slots"] == 99
    assert info["invalid_source_items_removed"] == 3


def test_popularity_only_quota_matches_source_order():
    retriever = synthetic_retriever()
    ranked = {"popularity": hits(0), "content": hits(20), "neural": hits(40)}
    ids, _ = retriever.merge([], ranked, 100, (100, 0, 0), details=False)
    assert ids == [hit.article_id for hit in ranked["popularity"][:100]]


def test_serving_imports_do_not_require_matplotlib(monkeypatch):
    import importlib
    import sys

    monkeypatch.setitem(sys.modules, "matplotlib", None)
    sys.modules.pop("pulserank.multisource", None)
    sys.modules.pop("pulserank.final_catalogue", None)
    importlib.import_module("pulserank.final_catalogue")
