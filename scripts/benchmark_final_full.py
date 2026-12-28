"""Direct warm full-feed latency on the predeclared 2,048 test histories."""
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import psutil
import pyarrow.parquet as pq
import torch

from pulserank.final_catalogue import load_components
from pulserank.lambdamart_ranker import LambdaMARTRanker
from pulserank.ranking_features import HistoricalState, RankingFeatureBuilder
from pulserank.reranking import FeedReranker, FinalFeedService, RerankConfig

out = Path("reports/final")
frozen = json.loads((out / "frozen_configuration.json").read_text())
if frozen["selected"]["candidate_budget"] != 500 or frozen["selected"]["mmr_lambda"] != .85:
    raise ValueError("frozen full-feed configuration differs")
torch.set_num_threads(min(4, torch.get_num_threads()))
retriever, store = load_components()
builder = RankingFeatureBuilder(store, HistoricalState.load(Path("artifacts/ranking")))
ranker = LambdaMARTRanker.load(Path("artifacts/ranking/lambdamart"), Path("data/processed/ranking/feature_schema.json"))
service = FinalFeedService(retriever, builder, ranker, FeedReranker(RerankConfig("mmr", .85)), store)
source = pq.read_table("data/processed/temporal/test/impressions.parquet", columns=["timestamp", "history"])
indices = np.linspace(0, 73151, 2048, dtype=np.int64)
sample = source.take(indices).to_pylist()
durations = []
process = psutil.Process()
peak = process.memory_info().rss
for number, row in enumerate(sample, 1):
    start = perf_counter()
    feed, _ = service.recommend(row["history"] or [], row["timestamp"], feed_size=20,
                                 candidate_count=500, allocation=(70, 20, 10))
    durations.append((perf_counter()-start)*1000)
    if len(feed) != 20:
        raise ValueError("full service failed to fill feed")
    if number % 64 == 0:
        peak = max(peak, process.memory_info().rss)
    if number % 256 == 0:
        print(f"benchmarked {number}/2048 full test feeds", flush=True)
latency = json.loads((out / "latency.json").read_text())
latency["complete_pipeline"] = {f"p{p}_ms": float(np.percentile(durations, p)) for p in (50, 95, 99)}
latency["complete_pipeline_scope"] = "direct warm FinalFeedService wall clock on the same 2048 fixed test histories; excludes artifact loading, Parquet decoding and metric accumulation"
latency["rss_peak_sampled_bytes"] = max(latency["rss_peak_sampled_bytes"], peak)
(out / "latency.json").write_text(json.dumps(latency, indent=2)+"\n", encoding="utf-8")
print(json.dumps(latency["complete_pipeline"], indent=2))
