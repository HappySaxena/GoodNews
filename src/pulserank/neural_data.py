"""Phase 3A compact article features and reproducible impression-local examples."""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
from scipy import sparse
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import normalize
from torch.utils.data import DataLoader, Dataset

from pulserank.content import ArticleFeatures
from pulserank.popularity import load_eligible


def fit_compact_articles(content_dir: Path, output: Path, *, dimensions: int = 128, seed: int = 42,
                         eligible_ids: frozenset[str] | None = None):
    """Fit SVD only to the existing train-fitted sparse TF-IDF article matrix."""
    features = ArticleFeatures.load(content_dir)
    if eligible_ids is not None and set(features.ids) != set(eligible_ids):
        raise ValueError("content article IDs differ from train-known eligible catalogue")
    if dimensions < 1 or dimensions >= min(features.text.shape):
        raise ValueError("invalid SVD dimensions for article matrix")
    svd = TruncatedSVD(n_components=dimensions, random_state=seed, n_iter=5)
    text = svd.fit_transform(features.text).astype(np.float32)
    text = normalize(text, norm="l2").astype(np.float32)
    category = features.category.astype(np.float32)
    combined = np.concatenate((text, category.toarray()), axis=1)
    # Row zero is reserved for unknown IDs and padding. The original sparse
    # 47k-by-30k TF-IDF matrix is never densified.
    matrix = np.vstack((np.zeros((1, combined.shape[1]), dtype=np.float32), combined))
    output.mkdir(parents=True, exist_ok=True)
    np.save(output / "article_features.npy", matrix)
    (output / "article_ids.json").write_text(json.dumps(features.ids) + "\n", encoding="utf-8")
    import joblib
    joblib.dump(svd, output / "text_svd.joblib")
    metadata = {"articles": len(features.ids), "text_dimensions": dimensions,
                "category_dimensions": category.shape[1], "combined_dimensions": matrix.shape[1],
                "padding_index": 0, "seed": seed,
                "explained_variance_ratio_sum": float(svd.explained_variance_ratio_.sum()),
                "fit_scope": "existing train-fitted TF-IDF features for training-known article IDs only",
                "source": str(content_dir).replace("\\", "/")}
    (output / "feature_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    return metadata


def load_article_index(path: Path) -> dict[str, int]:
    ids = json.loads((path / "article_ids.json").read_text(encoding="utf-8"))
    return {nid: i + 1 for i, nid in enumerate(ids)}


def prepare_training_examples(impressions: Path, article_dir: Path, output: Path,
                              *, max_history: int = 50, negatives_per_positive: int = 4, seed: int = 42):
    if max_history < 1 or negatives_per_positive < 1:
        raise ValueError("max_history and negatives_per_positive must be positive")
    index = load_article_index(article_dir)
    rng = np.random.default_rng(seed)
    history_values, offsets = [], [0]
    example_hist, positive_values, negative_values, negative_masks = [], [], [], []
    counts = Counter()
    # Only the temporal train path is accepted; the original source split
    # value alone cannot distinguish train from validation.
    if impressions.parent.name != "train" or impressions.parent.parent.name != "temporal":
        raise ValueError("training examples require temporal/train impressions")
    for batch in pq.ParquetFile(impressions).iter_batches(batch_size=2_000,
                columns=["split", "history", "candidate_ids", "labels"]):
        splits, histories, candidate_groups, label_groups = (batch.column(i).to_pylist() for i in range(4))
        for source_split, history, candidates, labels in zip(splits, histories, candidate_groups, label_groups):
            if source_split != "train" or len(candidates) != len(labels):
                raise ValueError("invalid temporal training impression")
            counts["impressions"] += 1
            counts["empty_original_histories"] += not history
            recent = history[-max_history:]
            mapped_history = [index.get(nid, 0) for nid in recent]
            counts["missing_history_references"] += sum(i == 0 for i in mapped_history)
            counts["effective_empty_histories"] += not any(mapped_history)
            history_values.extend(mapped_history)
            offsets.append(len(history_values))
            history_set = set(history)
            positives = [nid for nid, label in zip(candidates, labels) if label == 1]
            counts["impressions_without_positives"] += not positives
            counts["impressions_multiple_positives"] += len(positives) > 1
            counts["max_positives_in_impression"] = max(counts["max_positives_in_impression"], len(positives))
            negative_pool = [index[nid] for nid, label in zip(candidates, labels)
                             if label == 0 and nid not in history_set and nid in index]
            counts["positive_occurrences"] += len(positives)
            counts["exposed_negative_occurrences"] += sum(label == 0 for label in labels)
            counts["history_excluded_negatives"] += sum(label == 0 and nid in history_set for nid, label in zip(candidates, labels))
            counts["unknown_negative_articles"] += sum(label == 0 and nid not in index for nid, label in zip(candidates, labels))
            if not negative_pool and positives:
                counts["impressions_without_usable_negatives"] += 1
            for nid in positives:
                if nid in history_set:
                    counts["discarded_positive_in_history"] += 1
                    continue
                if nid not in index:
                    counts["discarded_unknown_positive"] += 1
                    continue
                if not negative_pool:
                    counts["discarded_no_negative"] += 1
                    continue
                n = min(negatives_per_positive, len(negative_pool))
                picked = rng.choice(negative_pool, size=n, replace=False).tolist()
                negative_values.append(picked + [0] * (negatives_per_positive - n))
                negative_masks.append([True] * n + [False] * (negatives_per_positive - n))
                example_hist.append(counts["impressions"] - 1)
                positive_values.append(index[nid])
                counts["examples"] += 1
                counts["examples_from_empty_histories"] += not history
                counts["sampled_negatives"] += n
                counts["examples_with_padded_negatives"] += n < negatives_per_positive
    counts["discarded_examples"] = counts["positive_occurrences"] - counts["examples"]
    for key in ("discarded_positive_in_history", "discarded_unknown_positive", "discarded_no_negative",
                "impressions_without_usable_negatives", "unknown_negative_articles", "missing_history_references"):
        counts.setdefault(key, 0)
    if counts["examples"] + counts["discarded_examples"] != counts["positive_occurrences"]:
        raise ValueError("positive accounting mismatch")
    output.mkdir(parents=True, exist_ok=True)
    np.save(output / "history_values.npy", np.asarray(history_values, dtype=np.int32))
    np.save(output / "history_offsets.npy", np.asarray(offsets, dtype=np.int64))
    np.save(output / "example_history_index.npy", np.asarray(example_hist, dtype=np.int32))
    np.save(output / "positive_indices.npy", np.asarray(positive_values, dtype=np.int32))
    np.save(output / "negative_indices.npy", np.asarray(negative_values, dtype=np.int32).reshape(-1, negatives_per_positive))
    np.save(output / "negative_masks.npy", np.asarray(negative_masks, dtype=np.bool_).reshape(-1, negatives_per_positive))
    metadata = {"source": str(impressions).replace("\\", "/"), "seed": seed,
                "max_history": max_history, "negatives_per_positive": negatives_per_positive,
                "history_policy": "last max_history original pre-impression clicked IDs; unknown IDs map to padding zero",
                "candidate_policy": f"one example per eligible positive; up to {negatives_per_positive} exposed nonclicked, nonhistory, known negatives sampled without replacement",
                **dict(counts)}
    (output / "training_data_summary.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    return metadata


class TwoTowerDataset(Dataset):
    def __init__(self, path: Path):
        self.histories = np.load(path / "history_values.npy", mmap_mode="r")
        self.offsets = np.load(path / "history_offsets.npy", mmap_mode="r")
        self.example_history = np.load(path / "example_history_index.npy", mmap_mode="r")
        self.positives = np.load(path / "positive_indices.npy", mmap_mode="r")
        self.negatives = np.load(path / "negative_indices.npy", mmap_mode="r")
        self.negative_masks = np.load(path / "negative_masks.npy", mmap_mode="r")

    def __len__(self):
        return len(self.positives)

    def __getitem__(self, position):
        h = int(self.example_history[position])
        history = np.asarray(self.histories[self.offsets[h]:self.offsets[h + 1]], dtype=np.int64)
        return (history, int(self.positives[position]),
                np.asarray(self.negatives[position], dtype=np.int64),
                np.asarray(self.negative_masks[position], dtype=np.bool_))


def collate_examples(batch):
    width = max(1, max(len(row[0]) for row in batch))
    history = torch.zeros((len(batch), width), dtype=torch.long)
    history_mask = torch.zeros((len(batch), width), dtype=torch.bool)
    for i, (items, *_rest) in enumerate(batch):
        if len(items):
            history[i, :len(items)] = torch.as_tensor(items.copy(), dtype=torch.long)
            history_mask[i, :len(items)] = history[i, :len(items)] != 0
    return {"history": history, "history_mask": history_mask,
            "positive": torch.tensor([r[1] for r in batch], dtype=torch.long),
            "negatives": torch.as_tensor(np.stack([r[2] for r in batch]).copy(), dtype=torch.long),
            "negative_mask": torch.as_tensor(np.stack([r[3] for r in batch]).copy(), dtype=torch.bool)}


def make_dataloader(path: Path, *, batch_size: int = 128, shuffle: bool = True,
                    seed: int = 42, num_workers: int = 0) -> DataLoader:
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    generator = torch.Generator().manual_seed(seed)
    return DataLoader(TwoTowerDataset(path), batch_size=batch_size, shuffle=shuffle,
                      collate_fn=collate_examples, num_workers=num_workers, generator=generator,
                      pin_memory=torch.cuda.is_available())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--content-artifact", type=Path, default=Path("artifacts/content"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/two_tower"))
    parser.add_argument("--train-impressions", type=Path, default=Path("data/processed/temporal/train/impressions.parquet"))
    parser.add_argument("--eligibility", type=Path, default=Path("data/processed/temporal/article_eligibility.parquet"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-history", type=int, default=50)
    parser.add_argument("--negatives-per-positive", type=int, default=4)
    args = parser.parse_args()
    features = fit_compact_articles(args.content_artifact, args.output, seed=args.seed,
                                    eligible_ids=load_eligible(args.eligibility))
    examples = prepare_training_examples(args.train_impressions, args.output, args.output,
                                         max_history=args.max_history, negatives_per_positive=args.negatives_per_positive,
                                         seed=args.seed)
    print(json.dumps({"features": features, "training_examples": examples}, indent=2))


if __name__ == "__main__":
    main()
