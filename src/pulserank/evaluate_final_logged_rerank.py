"""Frozen relevance-only versus MMR 0.85 on every logged held-out impression."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from pulserank.prepare_final_ranking import load_test_article_store
from pulserank.evaluate_reranking import ordered_relevance
from pulserank.reranking import FeedReranker, RerankConfig, diversity_stats, text_similarity

ROOT = Path("data/processed/ranking/test")
OUT = Path("reports/final")


def main():
    frozen = json.loads((OUT / "frozen_configuration.json").read_text())
    if frozen["selected"]["mmr_lambda"] != .85:
        raise ValueError("frozen re-ranking configuration differs")
    store = load_test_article_store()
    scores = np.load(ROOT / "lambdamart_scores.npy", mmap_mode="r")
    features = pq.ParquetFile(ROOT / "features.parquet")
    groups = pq.ParquetFile(ROOT / "groups.parquet")
    if features.num_row_groups != groups.num_row_groups or len(scores) != features.metadata.num_rows:
        raise ValueError("logged test rows or scores differ")
    rerankers = {"relevance": FeedReranker(RerankConfig()), "mmr_0.85": FeedReranker(RerankConfig("mmr", .85))}
    sums = {name: {metric: 0. for metric in ("mrr", "ndcg_5", "ndcg_10", "precision_10", "unique_categories_10",
        "unique_categories_20", "category_concentration_10", "category_concentration_20", "long_tail_10", "long_tail_20",
        "similarity_sum_10", "similarity_sum_20", "similarity_pairs_10", "similarity_pairs_20")} for name in rerankers}
    count = offset = 0
    examples = []
    for rg in range(features.num_row_groups):
        frame = features.read_row_group(rg, columns=["impression_key", "news_id", "label", "category", "prior_exposures"]).to_pandas()
        group = groups.read_row_group(rg, columns=["impression_key", "group_size", "positive_count"]).to_pandas()
        cursor = 0
        for item in group.itertuples(index=False):
            end = cursor + item.group_size
            part = frame.iloc[cursor:end]
            if not (part.impression_key == item.impression_key).all() or int(part.label.sum()) != item.positive_count:
                raise ValueError("held-out logged group changed")
            ids = part.news_id.tolist(); y = part.label.to_numpy(dtype=np.int8)
            cats = part.category.tolist(); exposure = part.prior_exposures.to_numpy()
            relevance_scores = np.asarray(scores[offset+cursor:offset+end], dtype=np.float64)
            similarity = text_similarity(store, ids)
            base = sorted(range(len(ids)), key=lambda i: (-relevance_scores[i], ids[i]))
            result = {}
            for name, ranker in rerankers.items():
                top = ranker.rerank(ids, relevance_scores, cats, similarity, feed_size=20)
                selected = set(top)
                order = top + [i for i in base if i not in selected]
                metric = ordered_relevance(y, order)
                result[name] = (metric, top)
                for key in ("mrr", "ndcg_5", "ndcg_10", "precision_10"):
                    sums[name][key] += metric[key]
                for size in (10, 20):
                    diversity = diversity_stats(top[:size], cats, similarity, exposure)
                    for output_key, input_key in (("unique_categories", "unique_categories"),
                        ("category_concentration", "category_concentration"), ("long_tail", "long_tail_share")):
                        sums[name][f"{output_key}_{size}"] += diversity[input_key]
                    sums[name][f"similarity_sum_{size}"] += diversity["similarity_sum"]
                    sums[name][f"similarity_pairs_{size}"] += diversity["similarity_pairs"]
            if len(examples) < 12 and result["relevance"][0]["ndcg_10"] != result["mmr_0.85"][0]["ndcg_10"]:
                examples.append({"impression_key": item.impression_key,
                                 "clicked_ids": [nid for nid, label in zip(ids, y) if label],
                                 "relevance_top10": [ids[i] for i in result["relevance"][1][:10]],
                                 "mmr_top10": [ids[i] for i in result["mmr_0.85"][1][:10]],
                                 "relevance_ndcg_10": result["relevance"][0]["ndcg_10"],
                                 "mmr_ndcg_10": result["mmr_0.85"][0]["ndcg_10"]})
            cursor = end; count += 1
        if cursor != len(frame):
            raise ValueError("orphan test candidate rows")
        offset += len(frame)
        if (rg+1) % 20 == 0:
            print(f"re-ranked {rg+1}/{features.num_row_groups} test row groups", flush=True)
    if count != 73152 or offset != len(scores):
        raise ValueError("test re-ranking totals differ")
    rows = []
    for name, total in sums.items():
        item = {"strategy": name, "groups": count}
        for key in ("mrr", "ndcg_5", "ndcg_10", "precision_10", "unique_categories_10", "unique_categories_20",
                    "category_concentration_10", "category_concentration_20", "long_tail_10", "long_tail_20"):
            item[key] = total[key]/count
        for size in (10, 20):
            pairs = total[f"similarity_pairs_{size}"]
            item[f"intra_list_diversity_{size}"] = 1-total[f"similarity_sum_{size}"]/pairs if pairs else None
            item[f"valid_similarity_pairs_{size}"] = pairs
        rows.append(item)
    test = pd.DataFrame(rows)
    validation = pd.read_csv("reports/reranking/logged_validation_metrics.csv")
    comparison = test.merge(validation, on="strategy", suffixes=("_test", "_validation"))
    test.to_csv(OUT / "logged_reranking_metrics.csv", index=False)
    comparison.to_csv(OUT / "reranking_validation_vs_test.csv", index=False)
    (OUT / "logged_reranking_cases.json").write_text(json.dumps(examples, indent=2)+"\n", encoding="utf-8")
    print(test[["strategy", "ndcg_10", "intra_list_diversity_10"]].to_string(index=False))


if __name__ == "__main__":
    main()
