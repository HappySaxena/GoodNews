"""Create a local, private allowlisted bundle for frozen research inference."""
from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "artifacts/inference_bundle"
PATHS = (
    "artifacts/popularity/counts.parquet", "artifacts/popularity/metadata.json",
    "artifacts/content/article_index.parquet", "artifacts/content/article_text.npz",
    "artifacts/content/article_categories.npz", "artifacts/content/tfidf.joblib",
    "artifacts/content/category_encoder.joblib", "artifacts/two_tower/text_svd.joblib",
    "artifacts/two_tower/training/base/best.pt",
    "artifacts/final/test_catalogue/metadata.json", "artifacts/final/test_catalogue/article_ids.json",
    "artifacts/final/test_catalogue/article_features.npy", "artifacts/final/test_catalogue/index.faiss",
    "artifacts/ranking/train_cutoff_stats.parquet", "artifacts/ranking/metadata.json",
    "artifacts/ranking/lambdamart/model.txt", "artifacts/ranking/lambdamart/feature_schema.json",
    "data/processed/train/news.parquet", "data/processed/temporal/article_eligibility.parquet",
    "data/processed/temporal/split_metadata.json", "data/processed/ranking/feature_schema.json",
    "reports/final/frozen_configuration.json", "reports/final/retrieval_metrics_sample.csv",
    "reports/final/logged_ranking_metrics.csv", "reports/final/logged_reranking_metrics.csv",
    "reports/final/ablation_feed_metrics.csv", "reports/final/retrieval_validation_vs_test.csv",
    "reports/final/ranking_validation_vs_test.csv", "reports/final/reranking_validation_vs_test.csv",
    "reports/final/latency.json", "reports/final/test_eligibility_full.json",
    "reports/reranking/logged_validation_metrics.csv", "reports/faiss/latency.csv",
    "reports/faiss/ann_recall.csv", "reports/faiss/index_memory.json",
)


def main() -> None:
    files = []
    for name in PATHS:
        source = ROOT / name
        if not source.is_file():
            raise FileNotFoundError(source)
        digest = hashlib.sha256(source.read_bytes()).hexdigest()
        files.append({"path": name, "bytes": source.stat().st_size, "sha256": digest})
    frozen = json.loads((ROOT / "reports/final/frozen_configuration.json").read_text())
    included = {row["path"]: row["sha256"] for row in files}
    for key in ("popularity", "content_vocabulary", "content_vectors", "content_categories",
                "svd", "two_tower_checkpoint", "lambdamart", "ranking_schema", "test_eligibility"):
        entry = frozen["files_sha256"][key]
        if included.get(entry["path"]) != entry["sha256"]:
            raise ValueError(f"frozen checksum mismatch: {key}")
    if DEST.exists():
        raise FileExistsError(f"remove existing private bundle manually: {DEST}")
    for row in files:
        target = DEST / row["path"]
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / row["path"], target)
    manifest = {"purpose": "private frozen inference only", "files": files,
                "total_bytes": sum(row["bytes"] for row in files)}
    (DEST / "bundle_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({"files": len(files), "total_bytes": manifest["total_bytes"],
                      "bundle_path": str(DEST)}, indent=2))


if __name__ == "__main__":
    main()
