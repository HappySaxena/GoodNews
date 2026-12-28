"""Write the Phase 7 analysis plan before opening held-out click labels."""
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(".")
OUT = Path("reports/final/frozen_configuration.json")
FILES = {
    "popularity": "artifacts/popularity/counts.parquet",
    "content_vocabulary": "artifacts/content/tfidf.joblib",
    "content_vectors": "artifacts/content/article_text.npz",
    "content_categories": "artifacts/content/category_encoder.joblib",
    "svd": "artifacts/two_tower/text_svd.joblib",
    "two_tower_checkpoint": "artifacts/two_tower/training/base/best.pt",
    "validation_faiss_flatip": "artifacts/faiss/flat/index.faiss",
    "lambdamart": "artifacts/ranking/lambdamart/model.txt",
    "pointwise_lightgbm": "artifacts/ranking/lightgbm/model.txt",
    "logistic": "artifacts/ranking/logistic/ranker.joblib",
    "ranking_schema": "data/processed/ranking/feature_schema.json",
    "test_eligibility": "data/processed/temporal/article_eligibility.parquet",
}

def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024*1024), b""):
            digest.update(block)
    return digest.hexdigest()

def main():
    if OUT.exists():
        raise FileExistsError("Phase 7 configuration is already frozen")
    pop = json.loads(Path("reports/baselines/selection.json").read_text())
    content = json.loads(Path("reports/content/selection.json").read_text())
    neural = json.loads(Path("artifacts/two_tower/training/base/training_config.json").read_text())
    faiss = json.loads(Path("artifacts/faiss/flat/metadata.json").read_text())
    allocation = json.loads(Path("reports/multisource/selection.json").read_text())
    reranking = json.loads(Path("reports/reranking/selection.json").read_text())
    if (pop["selected_strategy"], pop["selected_alpha"], content["selected_weight"],
        faiss["kind"], allocation["selected_allocation"], reranking["primary_ranker"],
        reranking["selected_strategy"]) != ("smoothed_ctr", 100., .75, "flat", "pop70_content20_neural10", "lambdamart", "mmr_0.85"):
        raise ValueError("validation-selected configuration changed")
    document = {
        "frozen_at_utc": datetime.now(timezone.utc).isoformat(),
        "held_out_labels_accessed_before_freeze": False,
        "test_impressions": 73152,
        "test_policy": "original MIND dev, original histories; frozen temporal-train feedback counts; metadata transformed with frozen train-fitted encoders",
        "eligibility": "first observed strictly before test cutoff; exclude original pre-impression history IDs",
        "selected": {"popularity": {"scorer": "smoothed_ctr", "alpha": 100},
                     "content": {"text_weight": .75, "category_weight": .25},
                     "two_tower": {"checkpoint": FILES["two_tower_checkpoint"], "selected_epoch": 5,
                                    "config": neural},
                     "faiss": {"kind": "FlatIP", "metric": "inner product on unit vectors", "dimension": 64,
                               "source_metadata": faiss},
                     "allocation": {"popularity": 70, "content": 20, "neural": 10},
                     "candidate_budget": 500, "ranker": "lambdamart", "mmr_lambda": .85,
                     "feed_sizes": [10, 20]},
        "ablations": {"full": {"allocation": [70,20,10], "ranker": "lambdamart", "reranker": "mmr_0.85"},
                      "popularity_only": {"allocation": [100,0,0], "ranker": "lambdamart", "reranker": "mmr_0.85"},
                      "without_content": {"allocation": [90,0,10], "ranker": "lambdamart", "reranker": "mmr_0.85"},
                      "without_neural": {"allocation": [80,20,0], "ranker": "lambdamart", "reranker": "mmr_0.85"},
                      "pointwise_ranker": {"allocation": [70,20,10], "ranker": "pointwise_lightgbm", "reranker": "mmr_0.85"},
                      "without_mmr": {"allocation": [70,20,10], "ranker": "lambdamart", "reranker": "relevance"}},
        "quota_redistribution": "removed source percentage goes to popularity; largest-remainder quota rounding, source-order merge and deterministic backfill unchanged",
        "retrieval_k": [10,50,100,200,500],
        "metric_definitions": {
            "retrieval": "Phase 2A RetrievalAccumulator: per-impression unique clicked IDs; eligible means catalogue member and not in history; micro/macro eligible and all-positive recall with original denominators",
            "ranking": "Phase 5B rank_one_group: article-ID tie break, binary relevance, original logged candidate groups",
            "feed_recall": "observed clicked IDs among generated top-10/top-20 divided by original impression clicked-ID count; also eligible-hit denominator",
            "diversity": "Phase 6 valid-vector TF-IDF pair cosine, category count/concentration and train-frozen prior-exposure<=10 long tail"},
        "sampling": {"logged_ranking": "all 73,152 test impressions",
                     "retrieval_end_to_end_ablations": "2,048 evenly spaced original test impressions, np.linspace(0,73151,2048,dtype=int), fixed before labels",
                     "reason": "six K=500 retrieval and ranking pipelines plus neural and TF-IDF computation over 73,152 groups exceed CPU time budget"},
        "files_sha256": {name: {"path": path, "sha256": sha256(path), "bytes": Path(path).stat().st_size} for name, path in FILES.items()},
        "no_test_based_tuning": True,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(document, indent=2)+"\n", encoding="utf-8")
    print(OUT)

if __name__ == "__main__":
    main()
