"""Strict, split-preserving MIND-small ingestion."""
from __future__ import annotations

import argparse
import json
import re
import shutil
import urllib.request
import zipfile
from collections import Counter
from datetime import datetime
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

URLS = {
    "train": "https://mind201910small.blob.core.windows.net/release/MINDsmall_train.zip",
    "dev": "https://mind201910small.blob.core.windows.net/release/MINDsmall_dev.zip",
}
NEWS_FIELDS = ("news_id", "category", "subcategory", "title", "abstract", "url", "title_entities", "abstract_entities")
STAMP = "%m/%d/%Y %I:%M:%S %p"
NEWS_SCHEMA = pa.schema([pa.field("split", pa.string()), pa.field("news_id", pa.string())] + [pa.field(x, pa.string()) for x in NEWS_FIELDS[1:]])
IMP_SCHEMA = pa.schema([
    pa.field("split", pa.string()), pa.field("impression_key", pa.string()),
    pa.field("impression_id", pa.string()), pa.field("user_id", pa.string()),
    pa.field("timestamp", pa.timestamp("us")), pa.field("history", pa.list_(pa.string())),
    pa.field("candidate_ids", pa.list_(pa.string())), pa.field("labels", pa.list_(pa.int8())),
])
CAND_SCHEMA = pa.schema([
    pa.field("split", pa.string()), pa.field("impression_key", pa.string()),
    pa.field("position", pa.int32()), pa.field("news_id", pa.string()), pa.field("label", pa.int8()),
])


class DataValidationError(ValueError):
    pass


def rows(path: Path, columns: int):
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        for line_no, line in enumerate(handle, 1):
            fields = line.rstrip("\r\n").split("\t")
            if len(fields) != columns:
                raise DataValidationError(f"{path}:{line_no}: expected {columns} columns, got {len(fields)}")
            yield line_no, fields


def parse_news(fields: list[str], split: str) -> dict:
    if len(fields) != 8 or not fields[0]:
        raise DataValidationError("news row requires 8 columns and a news ID")
    for name, value in zip(NEWS_FIELDS[-2:], fields[-2:]):
        if value:
            try:
                json.loads(value)
            except json.JSONDecodeError as exc:
                raise DataValidationError(f"invalid {name} JSON: {exc}") from exc
    return {"split": split, **dict(zip(NEWS_FIELDS, fields))}


def parse_behavior(fields: list[str], split: str) -> tuple[dict, list[dict]]:
    if len(fields) != 5 or not fields[0] or not fields[1]:
        raise DataValidationError("behavior requires 5 columns, impression ID and user ID")
    try:
        stamp = datetime.strptime(fields[2], STAMP)
    except ValueError as exc:
        raise DataValidationError(f"invalid timestamp {fields[2]!r}") from exc
    history = fields[3].split() if fields[3].strip() else []
    if any(not re.fullmatch(r"N\d+", item) for item in history):
        raise DataValidationError("invalid history news ID")
    tokens = fields[4].split()
    if not tokens:
        raise DataValidationError("empty candidate group")
    candidate_ids, labels = [], []
    for token in tokens:
        match = re.fullmatch(r"(N\d+)-([01])", token)
        if not match:
            raise DataValidationError(f"malformed candidate label {token!r}")
        candidate_ids.append(match[1])
        labels.append(int(match[2]))
    if len(set(candidate_ids)) != len(candidate_ids):
        raise DataValidationError("duplicate candidate within impression")
    key = f"{split}:{fields[0]}"
    impression = dict(split=split, impression_key=key, impression_id=fields[0],
                      user_id=fields[1], timestamp=stamp, history=history,
                      candidate_ids=candidate_ids, labels=labels)
    candidates = [dict(split=split, impression_key=key, position=i, news_id=nid, label=label)
                  for i, (nid, label) in enumerate(zip(candidate_ids, labels))]
    return impression, candidates


def download_and_extract(split: str, raw: Path, archive: Path | None = None) -> Path:
    target = raw / split
    required = ("news.tsv", "behaviors.tsv")
    if all((target / name).exists() for name in required):
        return target
    raw.mkdir(parents=True, exist_ok=True)
    archive = archive or raw / f"MINDsmall_{split}.zip"
    if not archive.exists():
        partial = archive.with_suffix(".zip.part")
        try:
            with urllib.request.urlopen(URLS[split], timeout=60) as response, partial.open("wb") as out:
                shutil.copyfileobj(response, out)
            partial.replace(archive)
        except Exception as exc:
            partial.unlink(missing_ok=True)
            raise RuntimeError(f"Download failed for {split}: {exc}. Place MINDsmall_{split}.zip in {raw} or use --{split}-archive.") from exc
    if not zipfile.is_zipfile(archive):
        raise DataValidationError(
            f"{archive}: not a ZIP archive. The file may be a download error page; "
            "replace it with the official MIND-small archive."
        )
    with zipfile.ZipFile(archive) as zf:
        members = {Path(info.filename).name: info for info in zf.infolist() if not info.is_dir()}
        missing = set(required) - members.keys()
        if missing:
            raise DataValidationError(f"{archive}: missing {sorted(missing)}")
        target.mkdir(parents=True, exist_ok=True)
        for name in required + ("entity_embedding.vec", "relation_embedding.vec"):
            if name in members and not (target / name).exists():
                with zf.open(members[name]) as source, (target / name).open("wb") as dest:
                    shutil.copyfileobj(source, dest)
    return target


def _write_batch(writer, batch: list[dict], schema):
    if batch:
        writer.write_table(pa.Table.from_pylist(batch, schema=schema))
        batch.clear()


def ingest_split(split: str, source: Path, destination: Path) -> dict:
    destination.mkdir(parents=True, exist_ok=True)
    counts = Counter()
    ids, users, news = set(), set(), {}
    for line_no, fields in rows(source / "news.tsv", 8):
        try:
            item = parse_news(fields, split)
        except DataValidationError as exc:
            raise DataValidationError(f"{source / 'news.tsv'}:{line_no}: {exc}") from exc
        previous = news.get(item["news_id"])
        if previous is not None:
            counts["duplicate_news_rows"] += 1
            if previous != item:
                raise DataValidationError(f"{source / 'news.tsv'}:{line_no}: conflicting metadata for {item['news_id']}")
            continue
        news[item["news_id"]] = item
        for field in NEWS_FIELDS[1:]:
            if not item[field]:
                counts[f"missing_{field}"] += 1
    pq.write_table(pa.Table.from_pylist(list(news.values()), schema=NEWS_SCHEMA), destination / "news.parquet", compression="zstd")
    imp_batch, cand_batch = [], []
    with pq.ParquetWriter(destination / "impressions.parquet", IMP_SCHEMA, compression="zstd") as iw, pq.ParquetWriter(destination / "candidates.parquet", CAND_SCHEMA, compression="zstd") as cw:
        for line_no, fields in rows(source / "behaviors.tsv", 5):
            try:
                impression, candidates = parse_behavior(fields, split)
            except DataValidationError as exc:
                raise DataValidationError(f"{source / 'behaviors.tsv'}:{line_no}: {exc}") from exc
            key = impression["impression_key"]
            if key in ids:
                raise DataValidationError(f"{source / 'behaviors.tsv'}:{line_no}: duplicate impression key {key}")
            ids.add(key)
            users.add(impression["user_id"])
            counts["impressions"] += 1
            counts["candidates"] += len(candidates)
            counts["clicks"] += sum(impression["labels"])
            counts["empty_histories"] += not impression["history"]
            counts["missing_candidate_metadata"] += sum(c["news_id"] not in news for c in candidates)
            counts["missing_history_metadata"] += sum(nid not in news for nid in impression["history"])
            imp_batch.append(impression)
            cand_batch.extend(candidates)
            if len(imp_batch) >= 10000:
                _write_batch(iw, imp_batch, IMP_SCHEMA)
                _write_batch(cw, cand_batch, CAND_SCHEMA)
        _write_batch(iw, imp_batch, IMP_SCHEMA)
        _write_batch(cw, cand_batch, CAND_SCHEMA)
    counts["articles"] = len(news)
    counts["users"] = len(users)
    for name in ("duplicate_news_rows", "empty_histories", "missing_candidate_metadata", "missing_history_metadata") + tuple(f"missing_{field}" for field in NEWS_FIELDS[1:]):
        counts.setdefault(name, 0)
    result = dict(split=split, **counts)
    result["ctr"] = counts["clicks"] / counts["candidates"] if counts["candidates"] else 0.0
    result["validation_problems"] = []
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--train-archive", type=Path)
    parser.add_argument("--dev-archive", type=Path)
    args = parser.parse_args(argv)
    summary = {}
    for split in URLS:
        source = download_and_extract(split, args.raw_dir, getattr(args, f"{split}_archive"))
        summary[split] = ingest_split(split, source, args.output_dir / split)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "ingestion_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    try:
        main()
    except (DataValidationError, RuntimeError) as exc:
        raise SystemExit(str(exc)) from None
