import pytest
import pyarrow.parquet as pq

from pulserank.ingest import DataValidationError, ingest_split, parse_behavior, parse_news


def test_news_parser_and_empty_metadata():
    item = parse_news(["N1", "news", "world", "Title", "", "", "[]", "[]"], "train")
    assert item["abstract"] == ""
    with pytest.raises(DataValidationError, match="invalid title_entities"):
        parse_news(["N1", "", "", "", "", "", "broken", "[]"], "train")


def test_empty_history_and_group_order():
    impression, candidates = parse_behavior(["1", "U1", "11/15/2019 1:20:00 PM", "", "N2-0 N1-1"], "train")
    assert impression["history"] == []
    assert impression["candidate_ids"] == ["N2", "N1"]
    assert [c["position"] for c in candidates] == [0, 1]
    assert [c["label"] for c in candidates] == [0, 1]


@pytest.mark.parametrize("token", ["N1-2", "N1", "N1-a", "-1"])
def test_malformed_labels(token):
    with pytest.raises(DataValidationError, match="malformed candidate"):
        parse_behavior(["1", "U1", "11/15/2019 1:20:00 PM", "", token], "train")


def test_split_qualified_keys():
    row = ["1", "U1", "11/15/2019 1:20:00 PM", "", "N1-1"]
    assert parse_behavior(row, "train")[0]["impression_key"] != parse_behavior(row, "dev")[0]["impression_key"]


def test_ingest_duplicate_metadata_and_candidate_group(tmp_path):
    source = tmp_path / "raw"
    source.mkdir()
    row = "N1\tnews\tworld\tTitle\t\t\t[]\t[]\n"
    (source / "news.tsv").write_text(row + row)
    (source / "behaviors.tsv").write_text("1\tU1\t11/15/2019 1:20:00 PM\t\tN1-1 N2-0\n")
    result = ingest_split("train", source, tmp_path / "out")
    assert result["duplicate_news_rows"] == 1
    assert result["missing_candidate_metadata"] == 1
    assert result["candidates"] == 2
    assert pq.read_table(tmp_path / "out" / "candidates.parquet").column("impression_key").to_pylist() == ["train:1", "train:1"]
    (source / "news.tsv").write_text(row + row.replace("Title", "Other"))
    with pytest.raises(DataValidationError, match="conflicting metadata"):
        ingest_split("train", source, tmp_path / "other")


def test_duplicate_impression_id_rejected(tmp_path):
    source = tmp_path / "raw"
    source.mkdir()
    (source / "news.tsv").write_text("N1\tnews\tworld\tTitle\t\t\t[]\t[]\n")
    row = "1\tU1\t11/15/2019 1:20:00 PM\t\tN1-1\n"
    (source / "behaviors.tsv").write_text(row + row)
    with pytest.raises(DataValidationError, match="duplicate impression key"):
        ingest_split("train", source, tmp_path / "out")
