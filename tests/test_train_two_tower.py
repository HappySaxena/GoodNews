from datetime import datetime

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch

from pulserank.train_two_tower import TrainConfig, _load_checkpoint, _save_checkpoint, make_validation_subset
from pulserank.two_tower import TowerConfig, TwoTowerModel


def test_validation_subset_is_reproducible_and_keeps_groups(tmp_path):
    source = tmp_path / "validation.parquet"
    rows = [{"impression_key": f"train:{i}", "history": ["N1"],
             "candidate_ids": ["N2", "N3"], "labels": [1, 0],
             "timestamp": datetime(2019, 11, 14)} for i in range(20)]
    pq.write_table(pa.Table.from_pylist(rows), source)
    a, b = tmp_path / "a.parquet", tmp_path / "b.parquet"
    assert make_validation_subset(source, a, size=7, seed=42) == 7
    make_validation_subset(source, b, size=7, seed=42)
    assert pq.read_table(a).equals(pq.read_table(b))
    assert all(len(v) == 2 for v in pq.read_table(a, columns=["candidate_ids"]).column(0).to_pylist())


def test_checkpoint_roundtrip_and_config(tmp_path):
    torch.manual_seed(1)
    feature = torch.tensor([[0., 0.], [1., 0.], [0., 1.]])
    cfg = TowerConfig(embedding_dim=4, item_hidden_dim=8, user_hidden_dim=6, dropout=0)
    model = TwoTowerModel(feature, cfg)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001)
    scaler = torch.amp.GradScaler("cuda", enabled=False)
    before = model.encode_items(torch.tensor([1, 2])).detach().clone()
    path = tmp_path / "model.pt"
    _save_checkpoint(path, model, optimizer, scaler, 1, .1, .05, 1, 0, TrainConfig(), 128)
    with torch.no_grad():
        model.item_tower.mlp[0].weight.add_(1)
    state = _load_checkpoint(path, model, optimizer, scaler)
    assert state["epoch"] == 1
    assert state["best_100"] == .05
    assert torch.allclose(model.encode_items(torch.tensor([1, 2])), before)
    with pytest.raises(ValueError, match="experiment name"):
        TrainConfig(experiment="../bad")
