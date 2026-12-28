"""Frozen Phase 7 retrieval and generated-feed ablations on the prespecified sample."""
from __future__ import annotations

import json
import math
import platform
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import psutil
import torch

from pulserank.final_catalogue import load_components
from pulserank.lambdamart_ranker import LambdaMARTRanker
from pulserank.lightgbm_ranker import LightGBMRanker
from pulserank.multisource import SourceHit
from pulserank.popularity import load_artifact
from pulserank.ranking_features import HistoricalState, RankingFeatureBuilder
from pulserank.reranking import FeedReranker, RerankConfig, diversity_stats, text_similarity
from pulserank.retrieval_eval import RetrievalAccumulator

OUT = Path("reports/final")
KS = (10, 50, 100, 200, 500)


def percentiles(values):
    return {f"p{p}_ms": float(np.percentile(values, p)) for p in (50, 95, 99)}


def main():
    frozen = json.loads((OUT / "frozen_configuration.json").read_text())
    if frozen["sampling"]["retrieval_end_to_end_ablations"] != "2,048 evenly spaced original test impressions, np.linspace(0,73151,2048,dtype=int), fixed before labels":
        raise ValueError("Phase 7 sample plan changed")
    torch.set_num_threads(min(4, torch.get_num_threads()))
    retriever, store = load_components()
    builder = RankingFeatureBuilder(store, HistoricalState.load(Path("artifacts/ranking")))
    schema_path = Path("data/processed/ranking/feature_schema.json")
    lambda_ranker = LambdaMARTRanker.load(Path("artifacts/ranking/lambdamart"), schema_path)
    pointwise_ranker = LightGBMRanker.load(Path("artifacts/ranking/lightgbm"), schema_path)
    mmr = FeedReranker(RerankConfig("mmr", .85))
    relevance = FeedReranker(RerankConfig())
    source = pq.read_table("data/processed/temporal/test/impressions.parquet",
                           columns=["impression_key", "timestamp", "history", "candidate_ids", "labels"])
    if len(source) != 73152:
        raise ValueError("original held-out impression count changed")
    indices = np.linspace(0, 73151, 2048, dtype=np.int64)
    sample = source.take(indices).to_pylist()
    counts, _ = load_artifact(Path("artifacts/popularity"))
    exposure_order = sorted(retriever.eligible, key=lambda nid: (counts.get(nid, (0, 0))[0], nid))
    tail = frozenset(exposure_order[:math.floor(.8*len(exposure_order))])
    head = frozenset(exposure_order[-math.ceil(.01*len(exposure_order)):])
    retrieval_names = ("popularity", "content", "neural", "full")
    retrieval_acc = {name: RetrievalAccumulator(retriever.eligible, KS, tail_ids=tail, head_ids=head) for name in retrieval_names}
    ablations = frozen["ablations"]
    feed_acc = {name: RetrievalAccumulator(retriever.eligible, (10, 20), tail_ids=tail, head_ids=head) for name in ablations}
    stage = {name: [] for name in ("user_embedding", "candidate_retrieval", "feature_construction", "ranking", "reranking", "complete_pipeline")}
    feed_stats = {name: {10: [], 20: []} for name in ablations}
    failures = []
    process = psutil.Process()
    rss = [process.memory_info().rss]
    for impression_number, row in enumerate(sample):
        history = row["history"] or []
        candidate_ids, labels = row["candidate_ids"], row["labels"]
        t0 = perf_counter()
        # Shared three-source retrieval is computed once per impression. User embedding
        # timing is measured separately within the frozen neural source.
        pop_start = perf_counter()
        pop_ids = retriever.popularity.recommend_ids(history, 500)
        pop_hits = [SourceHit(nid, retriever.popularity.score(nid), "smoothed_ctr") for nid in pop_ids]
        pop_ms = (perf_counter()-pop_start)*1000
        content_start = perf_counter()
        content_rows = retriever.content.recommend(history, 500)
        content_hits = [SourceHit(item["article_id"], item["score"],
                                  "popularity_fallback" if item["fallback"] else "weighted_content_similarity")
                        for item in content_rows]
        content_ms = (perf_counter()-content_start)*1000
        neural = retriever.neural
        recent = [neural.article_lookup.get(nid, 0) for nid in history[-neural.model.config.max_history:]]
        user_ms = 0.
        neural_start = perf_counter()
        if any(recent):
            values = torch.tensor([recent], dtype=torch.long)
            user_start = perf_counter()
            with torch.inference_mode():
                user = neural.model.encode_users(values, values.ne(0))[0].cpu().numpy()
            user_ms = (perf_counter()-user_start)*1000
            neural_rows = neural.article_index.search(user, 500, excluded=history)
            neural_hits = [SourceHit(nid, score, "cosine_similarity") for nid, score in neural_rows]
        else:
            neural_hits = [SourceHit(nid, retriever.popularity.score(nid), "popularity_fallback") for nid in pop_ids]
        neural_ms = (perf_counter()-neural_start)*1000
        sources = {"popularity": pop_hits, "content": content_hits, "neural": neural_hits}
        prepared = retriever.prepare_ranked(history, sources)
        merge_start = perf_counter()
        merged = {"full": retriever.merge(history, sources, 500, (70, 20, 10), details=False, prepared=prepared)[0]}
        merge_ms = (perf_counter()-merge_start)*1000
        full_ids = merged["full"]
        if len(full_ids) != 500 or len(set(full_ids)) != 500 or set(full_ids) & set(history):
            raise ValueError("retrieval did not fill 500 eligible nonhistory IDs")
        retrieval_ms = (perf_counter()-t0)*1000-user_ms
        features_ms = ranking_ms = reranking_ms = 0.
        cached = {}
        for name in ("full", "popularity_only", "without_content", "without_neural"):
            if name != "full":
                merged[name] = retriever.merge(history, sources, 500, tuple(ablations[name]["allocation"]),
                                               details=False, prepared=prepared)[0]
            ids = merged[name]
            if len(ids) != 500 or len(set(ids)) != 500 or set(ids) & set(history):
                raise ValueError("ablation retrieval did not fill 500 eligible nonhistory IDs")
            tick = perf_counter()
            features = builder.build_candidates(history, ids, row["timestamp"])
            features_ms += (perf_counter()-tick)*1000 if name == "full" else 0
            tick = perf_counter()
            lambda_scores = lambda_ranker.predict_scores(features)
            ranking_ms += (perf_counter()-tick)*1000 if name == "full" else 0
            tick = perf_counter()
            similarity = text_similarity(store, ids)
            order = mmr.rerank(ids, lambda_scores, [item["category"] for item in features], similarity, feed_size=20)
            reranking_ms += (perf_counter()-tick)*1000 if name == "full" else 0
            cached[name] = (ids, features, lambda_scores, similarity, order)
            feed = [ids[i] for i in order]
            if name == "full":
                full_end = perf_counter()
                full_feed = feed
            feed_acc[name].add(history, candidate_ids, labels, feed, 0.)
            for size in (10, 20):
                info = diversity_stats(order[:size], [item["category"] for item in features], similarity,
                                       [item["prior_exposures"] for item in features])
                feed_stats[name][size].append(info)
            if name == "full":
                for source_name, source_ids, latency in (("popularity", pop_ids, pop_ms),
                    ("content", [hit.article_id for hit in content_hits], content_ms),
                    ("neural", [hit.article_id for hit in neural_hits], neural_ms),
                    ("full", full_ids, retrieval_ms+user_ms)):
                    retrieval_acc[source_name].add(history, candidate_ids, labels, source_ids, latency)
        ids, features, lambda_scores, similarity, order = cached["full"]
        tick = perf_counter()
        point_scores = pointwise_ranker.predict_proba(features)
        point_order = mmr.rerank(ids, point_scores, [item["category"] for item in features], similarity, feed_size=20)
        point_feed = [ids[i] for i in point_order]
        feed_acc["pointwise_ranker"].add(history, candidate_ids, labels, point_feed, 0.)
        rel_order = relevance.rerank(ids, lambda_scores, [item["category"] for item in features], similarity, feed_size=20)
        rel_feed = [ids[i] for i in rel_order]
        feed_acc["without_mmr"].add(history, candidate_ids, labels, rel_feed, 0.)
        for name, chosen in (("pointwise_ranker", point_order), ("without_mmr", rel_order)):
            for size in (10, 20):
                feed_stats[name][size].append(diversity_stats(chosen[:size], [item["category"] for item in features],
                                                            similarity, [item["prior_exposures"] for item in features]))
        stage["user_embedding"].append(user_ms)
        stage["candidate_retrieval"].append(retrieval_ms)
        stage["feature_construction"].append(features_ms)
        stage["ranking"].append(ranking_ms)
        stage["reranking"].append(reranking_ms)
        # Full pipeline is measured directly for the full configuration, before
        # processing ablation alternatives. Recompute end from the stage marks below.
        stage["complete_pipeline"].append((full_end-t0)*1000)
        positive = {nid for nid, label in zip(candidate_ids, labels) if label}
        if len(failures) < 12 and not positive.intersection(full_feed[:20]):
            failures.append({"impression_key": row["impression_key"], "history_length": len(history),
                             "clicked_ids": sorted(positive), "retrieved_clicked_ids": sorted(positive.intersection(full_ids)),
                             "feed_top20": full_feed})
        if (impression_number+1) % 32 == 0:
            rss.append(process.memory_info().rss)
        if (impression_number+1) % 256 == 0:
            print(f"evaluated {impression_number+1}/2048 held-out pipeline impressions", flush=True)
    retrieval_rows = [{"model": name, **metric} for name, acc in retrieval_acc.items() for metric in acc.finish()]
    pd.DataFrame(retrieval_rows).to_csv(OUT / "retrieval_metrics_sample.csv", index=False)
    feed_rows = [{"ablation": name, **metric} for name, acc in feed_acc.items() for metric in acc.finish()]
    pd.DataFrame(feed_rows).to_csv(OUT / "ablation_feed_metrics.csv", index=False)
    diversity_rows = []
    for name, by_size in feed_stats.items():
        for size, stats in by_size.items():
            pairs = sum(item["similarity_pairs"] for item in stats)
            diversity_rows.append({"ablation": name, "feed_size": size,
                "intra_list_diversity": 1-sum(item["similarity_sum"] for item in stats)/pairs if pairs else None,
                "unique_categories": float(np.mean([item["unique_categories"] for item in stats])),
                "category_concentration": float(np.mean([item["category_concentration"] for item in stats])),
                "long_tail_share": float(np.mean([item["long_tail_share"] for item in stats])),
                "valid_similarity_pairs": pairs})
    pd.DataFrame(diversity_rows).to_csv(OUT / "ablation_diversity.csv", index=False)
    latency = {name: percentiles(values) for name, values in stage.items()}
    latency["scope"] = "observed warm CPU wall clock on fixed 2048 test impressions; complete pipeline measured directly"
    latency["rss_start_bytes"] = rss[0]; latency["rss_peak_sampled_bytes"] = max(rss)
    latency["hardware"] = {"processor": platform.processor(), "logical_cores": psutil.cpu_count(),
                           "physical_cores": psutil.cpu_count(logical=False), "ram_bytes": psutil.virtual_memory().total,
                           "torch_threads": torch.get_num_threads(), "cuda": torch.cuda.is_available()}
    latency["artifact_sizes_bytes"] = {"test_flatip": Path("artifacts/final/test_catalogue/index.faiss").stat().st_size,
        "lambdamart": Path("artifacts/ranking/lambdamart/model.txt").stat().st_size,
        "pointwise_lightgbm": Path("artifacts/ranking/lightgbm/model.txt").stat().st_size,
        "two_tower_checkpoint": Path("artifacts/two_tower/training/base/best.pt").stat().st_size}
    (OUT / "latency.json").write_text(json.dumps(latency, indent=2)+"\n", encoding="utf-8")
    (OUT / "pipeline_failure_cases.json").write_text(json.dumps(failures, indent=2)+"\n", encoding="utf-8")
    (OUT / "sample_metadata.json").write_text(json.dumps({"rows": 2048, "indices": indices.tolist(),
        "candidate_budget": 500, "test_impressions_total": 73152,
        "sample_frozen_before_labels": True, "no_unexposed_negative_labels_assigned": True}, indent=2)+"\n", encoding="utf-8")
    print(json.dumps({"full_recall_all_10": feed_acc["full"].finish()[0]["micro_recall_all"],
                      "full_recall_all_20": feed_acc["full"].finish()[1]["micro_recall_all"]}, indent=2))


if __name__ == "__main__":
    main()
