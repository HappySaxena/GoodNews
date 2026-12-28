"""Frozen temporal-train popularity retrieval models."""
from __future__ import annotations

import argparse
import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

STRATEGIES = ("clicks", "exposures", "smoothed_ctr")
KS = (10, 50, 100, 200, 500)


@dataclass
class PopularityModel:
    strategy: str
    counts: dict[str, tuple[int, int]]  # article: (exposures, clicks)
    global_ctr: float
    eligible: frozenset[str]
    titles: dict[str, str]
    alpha: float = 100.0

    def __post_init__(self):
        if self.strategy not in STRATEGIES:
            raise ValueError(f"unknown strategy {self.strategy}")
        if self.alpha <= 0:
            raise ValueError("alpha must be positive")
        self._ordered = sorted(self.eligible, key=lambda nid: (-self.score(nid), nid))

    def score(self, news_id: str) -> float:
        exposures, clicks = self.counts.get(news_id, (0, 0))
        if self.strategy == "clicks":
            return float(clicks)
        if self.strategy == "exposures":
            return float(exposures)
        return (clicks + self.alpha * self.global_ctr) / (exposures + self.alpha)

    def recommend_ids(self, history: list[str] | tuple[str, ...], k: int) -> list[str]:
        if k < 1:
            raise ValueError("k must be positive")
        excluded = set(history)
        result = []
        for nid in self._ordered:
            if nid not in excluded:
                result.append(nid)
                if len(result) == k:
                    break
        return result

    def recommend(self, history: list[str] | tuple[str, ...], k: int) -> list[dict]:
        return [{"article_id": nid, "title": self.titles.get(nid, ""), "score": self.score(nid)}
                for nid in self.recommend_ids(history, k)]


def fit_training_counts(path: Path) -> tuple[dict[str, tuple[int, int]], float]:
    """Read only Phase 1C temporal-train candidates; no validation/test labels."""
    exposures, clicks = Counter(), Counter()
    for batch in pq.ParquetFile(path).iter_batches(batch_size=100_000, columns=["news_id", "label"]):
        ids, labels = batch.column(0).to_pylist(), batch.column(1).to_pylist()
        for nid, label in zip(ids, labels):
            exposures[nid] += 1
            clicks[nid] += label
    total_exposures = sum(exposures.values())
    if not total_exposures:
        raise ValueError("empty training candidate file")
    return {nid: (n, clicks[nid]) for nid, n in exposures.items()}, sum(clicks.values()) / total_exposures


def save_artifact(path: Path, counts: dict[str, tuple[int, int]], global_ctr: float, train_end: str):
    path.mkdir(parents=True, exist_ok=True)
    schema = pa.schema([("news_id", pa.string()), ("exposures", pa.int64()), ("clicks", pa.int64())])
    records = [{"news_id": nid, "exposures": values[0], "clicks": values[1]} for nid, values in sorted(counts.items())]
    pq.write_table(pa.Table.from_pylist(records, schema=schema), path / "counts.parquet", compression="zstd")
    (path / "metadata.json").write_text(json.dumps({"source": "temporal/train/candidates.parquet",
                                                      "train_end": train_end, "global_ctr": global_ctr,
                                                      "articles_with_exposures": len(counts)}, indent=2) + "\n", encoding="utf-8")


def load_artifact(path: Path) -> tuple[dict[str, tuple[int, int]], float]:
    records = pq.read_table(path / "counts.parquet").to_pylist()
    metadata = json.loads((path / "metadata.json").read_text(encoding="utf-8"))
    return {r["news_id"]: (r["exposures"], r["clicks"]) for r in records}, metadata["global_ctr"]


def load_eligible(path: Path, column: str = "eligible_validation") -> frozenset[str]:
    table = pq.read_table(path, columns=["news_id", column])
    return frozenset(nid for nid, flag in zip(table.column(0).to_pylist(), table.column(1).to_pylist()) if flag)


def load_titles(path: Path) -> dict[str, str]:
    table = pq.read_table(path, columns=["news_id", "title"])
    return dict(zip(table.column(0).to_pylist(), table.column(1).to_pylist()))


def main():
    parser = argparse.ArgumentParser(description="Return top-K eligible popularity recommendations")
    parser.add_argument("--artifact", type=Path, default=Path("artifacts/popularity"))
    parser.add_argument("--processed", type=Path, default=Path("data/processed"))
    parser.add_argument("--strategy", choices=STRATEGIES, default="clicks")
    parser.add_argument("--alpha", type=float, default=None)
    parser.add_argument("--k", type=int, choices=KS, default=10)
    parser.add_argument("--history", nargs="*", default=[], help="previously clicked article IDs to exclude")
    args = parser.parse_args()
    counts, ctr = load_artifact(args.artifact)
    if args.alpha is None:
        selection = json.loads((Path("reports/baselines") / "selection.json").read_text(encoding="utf-8"))
        alpha = selection["selected_alpha"]
    else:
        alpha = args.alpha
    model = PopularityModel(args.strategy, counts, ctr,
                            load_eligible(args.processed / "temporal/article_eligibility.parquet"),
                            load_titles(args.processed / "train/news.parquet"), alpha)
    print(json.dumps(model.recommend(args.history, args.k), indent=2))


if __name__ == "__main__":
    main()
