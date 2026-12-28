# Phase 4A: FAISS Vector Indexing and Retrieval

## Scope and artifacts

Phase 4A indexed the **47,367** normalized, 64-dimensional article embeddings from the frozen **Phase 3C selected epoch-5 checkpoint**. No Phase 3D checkpoint exists. The checkpoint was loaded in inference mode; no model weights or preprocessing were fitted or updated. The fixed prevalidation eligible catalogue and every impression's original pre-impression history were preserved. The original MIND dev test was not evaluated.

The index builder verifies float32 contiguous embeddings, finite values, L2 norms, dimensionality, unique article IDs, and exact agreement with the fixed eligible ID set. The benchmark also verifies the saved embeddings against the selected checkpoint and preprocessing table. `artifacts/faiss/{flat,hnsw}/` contains the serialized index, ordered article ID map, and metadata. Metadata records the FAISS version, checkpoint, feature, embedding, ID-map and serialized-index SHA-256 digests. Loading rejects changed artifacts or an incompatible index dimension, metric, kind, count or eligible catalogue.

The run used CPU FAISS **1.16.1**, Python **3.11.9**, NumPy **2.2.6**, Windows, and four FAISS/BLAS threads. A compatible `win_amd64` wheel installed successfully. CUDA FAISS was not used. If a Windows installation cannot find a compatible wheel, check Python version and 64-bit architecture or use a matching Linux environment. The optional project extra is `pip install '.[faiss,dev]'`; direct installation is `python -m pip install faiss-cpu psutil`.

## Index configuration and size

| Index | Metric | Parameters | Build time | Serialized disk | Isolated load RSS increase |
| --- | --- | --- | ---: | ---: | ---: |
| `IndexFlatIP` | Inner product on unit vectors | Exact | 0.006 s | 12,125,997 bytes | 12,242,944 bytes |
| `IndexHNSWFlat` | Inner product on unit vectors | M=16, efConstruction=100 | 1.23 s | 18,960,270 bytes | 19,185,664 bytes |

The HNSW index was searched with efSearch **600** and **1200**; its graph was built once. Index-load RSS was measured in a separate process for each index using `scripts/measure_faiss_memory.py`. It is an observed process-memory increase, not a precise allocator-level index size. The 47,367 × 64 source embedding array itself occupies **12,125,952 bytes** and is separate from the persisted index; the model and feature table require additional memory.

## Exact-search correctness

On the full **31,393-impression** temporal-validation set, FlatIP produced the **same eligible/all-positive recall and catalogue coverage at K=10, 50, 100, 200 and 500** as the Phase 3C NumPy/PyTorch exact scorer. The shared eligibility set, full-history exclusion and popularity fallback account for the same **48,488** clicked candidates, **30,319** history-adjusted eligible positives and **801** empty-history fallbacks.

A seeded **1,024-impression** neural-query sample compared ordered FlatIP results and scores directly with the existing NumPy exact search. The largest absolute score difference was **4.77 × 10⁻⁷**. **756/1,024** ordered top-500 lists were identical; **1,023/1,024** had identical top-500 article membership. Of 268 strict-order differences, nearly all changed ordering within the same set; one changed membership at the cutoff. There were **27** sampled impressions with an exactly tied score at the NumPy boundary. Float32 accumulation differences create near ties beyond those exact ties, so ordered-list equality is a stricter check than full-catalogue recall equality. Both implementations use a stable article-ID tie break for exactly equal scores. The discrepant membership is a floating-point boundary effect; the index is an exact inner-product index, not an ANN index.

Synthetic tests check exact scores within tolerance, article-ID tie ordering, repeated deterministic results, adaptive replacement of history-excluded articles, fallback, serialization, and rejection of changed embedding/checkpoint/index files. The retrieval API supports K=10, 50, 100, 200 and 500. For a supplied user vector it returns eligible article IDs and cosine similarity scores. For empty or unusable histories it returns the selected smoothed-CTR popularity fallback, with the CLI labeling those scores as fallback scores rather than cosine similarity.

## ANN quality and recommendation metrics

**ANN Recall@K** is the per-slot overlap with FlatIP's top-K eligible, history-filtered neighbors, pooled over the **30,592 neural-query impressions**. The 801 popularity-fallback impressions are excluded because they do not query the index. Recommendation Recall@K instead compares retrieved IDs with clicked candidates; it is reported with the Phase 2A/3C eligible and all-positive denominators. Approximation can replace one relevant neighbor with another, so clicked-positive recall need not move monotonically with ANN overlap.

| Index | ANN overlap @100 | ANN overlap @500 | Eligible micro R@100 | Eligible micro R@500 | All-positive micro R@100 | All-positive micro R@500 | Coverage @100 | Coverage @500 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| FlatIP | 100% | 100% | 2.180% | 5.709% | 1.363% | 3.570% | 6.663% | 22.602% |
| HNSW efSearch 600 | 99.487% | 99.296% | 2.190% | 5.699% | 1.369% | 3.564% | 6.718% | 22.797% |
| HNSW efSearch 1200 | 99.593% | 99.491% | 2.187% | 5.713% | 1.367% | 3.572% | 6.692% | 22.744% |

Full micro/macro recall and coverage for every K are in `recommendation_metrics.csv`; ANN overlap numerator and denominator for every K are in `ann_recall.csv`. The HNSW differences in clicked-positive recall are small and do not establish a recommendation-quality improvement. There are no unexposed negatives in these metrics.

## Latency and selection

All three indexes used the same precomputed user vectors and validation impressions in the same benchmark process. Warm search timing includes the persisted index's search, adaptive over-fetching, history filtering, tie ordering, and ID conversion. It excludes index loading and user-vector preparation. End-to-end timing adds original-history ID mapping and user-tower encoding, apportioned across batches of 128; it excludes Parquet decoding and metric aggregation. Percentiles are per impression. The 801 fallback impressions contribute to end-to-end latency but are excluded from warm vector-search percentiles.

| Index | Warm search p50 / p95 | End-to-end p50 / p95 |
| --- | ---: | ---: |
| FlatIP | 1.892 / 2.604 ms | 2.270 / 2.996 ms |
| HNSW efSearch 600 | 3.047 / 4.983 ms | 3.389 / 5.365 ms |
| HNSW efSearch 1200 | 2.948 / 5.069 ms | 3.331 / 5.390 ms |

On a separate seeded 1,024-impression exact-search sample, NumPy's existing scorer had p50/p95 **1.702/2.939 ms**, while FlatIP had **1.748/2.491 ms**. These sample timings vary between runs. Phase 3C's batched exact-retrieval timing used a different batching method and is not a directly controlled latency comparator. In this benchmark HNSW did **not** outperform FlatIP on the 47,367-article catalogue. Among HNSW settings, efSearch 1200 had higher ANN overlap at K=500 and slightly lower observed p50 than 600, but the small latency reversal should not be treated as a stable speed advantage.

The selected downstream index is **FlatIP**. The selection rule required HNSW ANN Recall@500 of at least 95% *and* lower warm p50 than FlatIP; both HNSW variants met the overlap threshold, but neither met the latency condition. FlatIP also preserves exact full-validation recommendation metrics and has the smaller index footprint.

## Reproduction and limits

```powershell
$env:PYTHONPATH=(Resolve-Path src).Path
python -m pulserank.faiss_index --kind flat
python -m pulserank.faiss_index --kind hnsw --m 16 --ef-construction 100 --ef-search 600
python -m pulserank.benchmark_faiss --m 16 --ef-construction 100 --ef-search 600 1200
python scripts/measure_faiss_memory.py
python scripts/execute_faiss_notebook.py
python -m pulserank.faiss_recommend --index artifacts/faiss/flat --k 10 --history N1 N2
python -m pytest -q
```

The benchmark's three full retrieval passes completed and wrote their CSV files. A NumPy integer caused the first final JSON write to fail; the serializer was fixed and `python scripts/finalize_faiss_benchmark.py` completed the saved run without repeating retrieval. That script also removed the 801 fallback impressions from ANN overlap denominators. A fresh benchmark run now includes both fixes. The report files include `summary.json`, `exact_agreement.json`, `index_metadata.json`, `index_memory.json`, latency/recall CSVs, and charts. `notebooks/05_faiss_retrieval.ipynb` executed all three code cells in process. The full test suite passed **37 tests**, and CLI smoke checks loaded both indexes and the popularity fallback.

The original MIND dev test stayed untouched. This phase adds no model training, multi-source retrieval, ranking, or frontend. Index measurements are specific to this CPU/Windows run and query workload; graph-search speed may change with catalogue size, thread count and hardware.
