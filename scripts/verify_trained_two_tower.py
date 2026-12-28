"""Verify best checkpoint reload, deterministic inference and shared item cache."""
import json
from pathlib import Path

import numpy as np
import torch

from pulserank.train_two_tower import load_trained_retriever
from pulserank.two_tower import TowerConfig, TwoTowerModel

root = Path("artifacts/two_tower")
run = root / "training/base"
state = torch.load(run / "best.pt", map_location="cpu", weights_only=False)
config = state["config"]
retriever = load_trained_retriever(run / "best.pt", root, Path("artifacts/popularity"),
                                   Path("data/processed"), device="cpu")
cached = retriever.item_embeddings.detach().cpu().numpy()
saved = np.load(run / "best_article_embeddings.npy", mmap_mode="r")
if not np.allclose(cached, saved, rtol=1e-5, atol=1e-6):
    raise RuntimeError("saved article embeddings differ from checkpoint output")
ids = retriever.article_ids
histories = [[ids[2], ids[8]], [ids[5]], []]
before = cached.copy()
first, _ = retriever.recommend_batch(histories, 10)
second, _ = retriever.recommend_batch(histories, 10)
if first != second or any(set(rec) & set(history) for rec, history in zip(first, histories)):
    raise RuntimeError("inference is not deterministic or failed history exclusion")
if not np.array_equal(before, retriever.item_embeddings.detach().cpu().numpy()):
    raise RuntimeError("requesting user changed article embeddings")
if first[-1] != retriever.fallback.recommend_ids([], 10):
    raise RuntimeError("empty-history popularity fallback differs")

torch.manual_seed(config["seed"])
initial = TwoTowerModel.from_feature_file(root / "article_features.npy",
            TowerConfig(embedding_dim=config["embedding_dim"], item_hidden_dim=config["item_hidden_dim"],
                        user_hidden_dim=config["user_hidden_dim"], dropout=config["dropout"],
                        temperature=config["temperature"], max_history=config["max_history"]))
trained = retriever.model
item_delta = (initial.item_tower.mlp[0].weight - trained.item_tower.mlp[0].weight.cpu()).norm().item()
user_delta = (initial.user_tower.mlp[0].weight - trained.user_tower.mlp[0].weight.cpu()).norm().item()
if item_delta <= 0 or user_delta <= 0:
    raise RuntimeError("both towers did not change from initialization")
result = {"checkpoint_epoch": state["epoch"], "article_embeddings_shape": list(saved.shape),
          "saved_embeddings_match_reloaded_checkpoint": True,
          "repeated_inference_identical": True,
          "article_embeddings_user_independent": True,
          "history_exclusion_verified": True, "empty_history_fallback_verified": True,
          "item_first_layer_weight_l2_change": item_delta,
          "user_first_layer_weight_l2_change": user_delta,
          "article_embedding_component_std": float(saved.std()),
          "final_test_evaluated": False}
path = Path("reports/neural/training_verification.json")
path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
print(json.dumps(result, indent=2))
