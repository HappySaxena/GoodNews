"""Label-free diversity audit on real selected multi-source retrieved candidates."""
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from pulserank.lambdamart_ranker import LambdaMARTRanker
from pulserank.multisource import load_selected
from pulserank.ranking_features import ArticleStore, HistoricalState, RankingFeatureBuilder
from pulserank.reranking import FeedReranker, RerankConfig, diversity_stats, text_similarity

report = Path("reports/reranking")
selection = json.loads((report / "selection.json").read_text())
retriever = load_selected()
store = ArticleStore.load(Path("artifacts/content"), Path("data/processed/train/news.parquet"))
builder = RankingFeatureBuilder(store, HistoricalState.load(Path("artifacts/ranking")))
ranker = LambdaMARTRanker.load(Path("artifacts/ranking/lambdamart"), Path("data/processed/ranking/feature_schema.json"))
impressions = pq.read_table("data/processed/temporal/validation/impressions.parquet",
                            columns=["impression_key", "timestamp", "history"]).to_pandas()
chosen_rows = np.linspace(0, len(impressions)-1, 64, dtype=int)
configs = {"relevance": RerankConfig(), "selected": RerankConfig(**selection["configurations"][selection["selected_strategy"]])}
rerankers = {name: FeedReranker(config) for name, config in configs.items()}
rows, examples = [], []
for sample_number, row_index in enumerate(chosen_rows):
    impression = impressions.iloc[row_index]
    history = impression.history if isinstance(impression.history, list) else list(impression.history)
    start = perf_counter()
    retrieved, _ = retriever.recommend(history, 500, (70, 20, 10))
    ids = [candidate["article_id"] for candidate in retrieved]
    if len(ids) != 500 or len(set(ids)) != 500 or set(ids) & set(history):
        raise ValueError("selected retrieval produced invalid candidates")
    feature_rows = builder.build_candidates(history, ids, impression.timestamp)
    scores = ranker.predict_scores(feature_rows)
    cats = [item["category"] for item in feature_rows]
    exposures = [item["prior_exposures"] for item in feature_rows]
    sim = text_similarity(store, ids)
    for name, reranker in rerankers.items():
        tick = perf_counter(); order = reranker.rerank(ids, scores, cats, sim, feed_size=20)
        duration_ms = (perf_counter()-tick)*1000
        for size in (10, 20):
            stat = diversity_stats(order[:size], cats, sim, exposures)
            rows.append({"sample_number": sample_number, "strategy": name, "feed_size": size,
                         "unique_categories": stat["unique_categories"],
                         "category_concentration": stat["category_concentration"],
                         "long_tail_share": stat["long_tail_share"],
                         "intra_list_diversity": 1-stat["similarity_sum"]/stat["similarity_pairs"] if stat["similarity_pairs"] else None,
                         "valid_similarity_pairs": stat["similarity_pairs"],
                         "rerank_latency_ms": duration_ms, "retrieved_candidates": len(ids)})
        if sample_number < 3:
            examples.append({"sample_number": sample_number, "strategy": name,
                             "feed": [{"article_id": ids[i], "title": retrieved[i]["title"],
                                       "category": cats[i], "rank_score": float(scores[i])} for i in order[:10]]})
    if (sample_number+1) % 16 == 0:
        print(f"audited {sample_number+1}/64 retrieved impressions", flush=True)
table = pd.DataFrame(rows)
table.to_csv(report / "retrieved_diversity_sample.csv", index=False)
summary = table.groupby(["strategy", "feed_size"], as_index=False).agg(
    impressions=("sample_number", "nunique"), mean_intra_list_diversity=("intra_list_diversity", "mean"),
    mean_unique_categories=("unique_categories", "mean"),
    mean_category_concentration=("category_concentration", "mean"),
    mean_long_tail_share=("long_tail_share", "mean"),
    mean_rerank_latency_ms=("rerank_latency_ms", "mean"),
    total_valid_similarity_pairs=("valid_similarity_pairs", "sum"))
summary.to_csv(report / "retrieved_diversity_summary.csv", index=False)
top10 = summary[summary.feed_size == 10]
fig, axes = plt.subplots(1, 2, figsize=(9, 4))
axes[0].bar(top10.strategy, top10.mean_unique_categories)
axes[0].set(ylabel="Mean unique categories @10")
axes[1].bar(top10.strategy, top10.mean_category_concentration)
axes[1].set(ylabel="Mean category concentration @10")
fig.tight_layout(); fig.savefig(report / "retrieved_diversity.png", dpi=140); plt.close(fig)
(report / "retrieved_example_feeds.json").write_text(json.dumps(examples, indent=2)+"\n", encoding="utf-8")
(report / "retrieved_sample_metadata.json").write_text(json.dumps({"sample_size": 64,
    "sampling": "64 evenly spaced temporal-validation impressions, original order",
    "candidate_source": "actual selected 70/20/10 multi-source retriever, K=500",
    "labels_read": False, "ranking_relevance_metrics_computed": False,
    "sample_row_indices": chosen_rows.tolist()}, indent=2)+"\n", encoding="utf-8")
print(summary.to_string(index=False))
