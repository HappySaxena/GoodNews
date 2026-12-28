"""Phase 3A one-batch architecture check and synthetic-only overfit smoke test."""
import json
from pathlib import Path

import numpy as np
import torch

from pulserank.neural_data import make_dataloader
from pulserank.two_tower import TowerConfig, TwoTowerModel

torch.set_num_threads(1)
root = Path("artifacts/two_tower")
features = np.load(root / "article_features.npy", mmap_mode="r")
summary = json.loads((root / "training_data_summary.json").read_text(encoding="utf-8"))
loader = make_dataloader(root, batch_size=32, shuffle=False)
batch = next(iter(loader))
config = TowerConfig()
model = TwoTowerModel.from_feature_file(root / "article_features.npy", config)
logits = model(batch["history"], batch["history_mask"], batch["positive"],
               batch["negatives"], batch["negative_mask"])
loss = model.contrastive_loss(batch["history"], batch["history_mask"], batch["positive"],
                              batch["negatives"], batch["negative_mask"])
loss.backward()
item_grad = float(model.item_tower.mlp[0].weight.grad.abs().sum())
user_grad = float(model.user_tower.mlp[0].weight.grad.abs().sum())
if logits.shape != (32, 5) or item_grad <= 0 or user_grad <= 0:
    raise RuntimeError("real-batch forward/backward validation failed")
with torch.no_grad():
    item_shape = list(model.encode_items(batch["positive"]).shape)
    user_shape = list(model.encode_users(batch["history"], batch["history_mask"]).shape)
if item_shape != [32, 64] or user_shape != [32, 64]:
    raise RuntimeError("independent tower embedding shape mismatch")

# Only these two synthetic examples receive optimizer steps; real MIND data is
# never used for a full training run in Phase 3A.
torch.manual_seed(7)
toy_features = torch.tensor([[0., 0.], [1., 0.], [1., 0.], [0., 1.], [0., 1.]])
toy = TwoTowerModel(toy_features, TowerConfig(embedding_dim=8, item_hidden_dim=16,
                                              user_hidden_dim=12, dropout=0, temperature=.2))
optimizer = torch.optim.Adam(toy.parameters(), lr=.02)
history = torch.tensor([[1], [3]])
mask = torch.ones_like(history, dtype=torch.bool)
positive = torch.tensor([2, 4])
negative = torch.tensor([[3], [2]])
negative_mask = torch.ones_like(negative, dtype=torch.bool)
initial = toy.contrastive_loss(history, mask, positive, negative, negative_mask).item()
for _ in range(80):
    optimizer.zero_grad()
    toy_loss = toy.contrastive_loss(history, mask, positive, negative, negative_mask)
    toy_loss.backward()
    optimizer.step()
final = toy.contrastive_loss(history, mask, positive, negative, negative_mask).item()
if final >= initial * .2:
    raise RuntimeError("synthetic overfit smoke test did not reduce loss enough")

count = model.trainable_parameters
result = {
    "real_batch_size": 32, "real_batch_logits_shape": list(logits.shape),
    "independent_item_embedding_shape": item_shape, "independent_user_embedding_shape": user_shape,
    "item_tower_gradient_l1": item_grad, "user_tower_gradient_l1": user_grad,
    "trainable_parameter_count": count,
    "frozen_article_feature_mib": features.nbytes / (1024 ** 2),
    "trainable_parameter_fp32_mib": count * 4 / (1024 ** 2),
    "estimated_batch_128_lookup_mib": 128 * (config.max_history + 5) * features.shape[1] * 4 / (1024 ** 2),
    "estimated_batch_128_item_hidden_mib": 128 * (config.max_history + 5) * config.item_hidden_dim * 4 / (1024 ** 2),
    "synthetic_initial_loss": initial, "synthetic_final_loss": final,
    "synthetic_optimizer_steps": 80,
    "cuda_available_in_validation_environment": torch.cuda.is_available(),
    "full_training_performed": False,
    "training_examples_prepared": summary["examples"],
}
out = Path("reports/neural")
out.mkdir(parents=True, exist_ok=True)
(out / "architecture_validation.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
print(json.dumps(result, indent=2))
