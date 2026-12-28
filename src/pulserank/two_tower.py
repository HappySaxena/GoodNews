"""Phase 3A shared-article-encoder two-tower architecture; no full training."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from pulserank.popularity import PopularityModel


@dataclass(frozen=True)
class TowerConfig:
    embedding_dim: int = 64
    item_hidden_dim: int = 256
    user_hidden_dim: int = 128
    dropout: float = 0.1
    temperature: float = 0.1
    max_history: int = 50

    def __post_init__(self):
        if min(self.embedding_dim, self.item_hidden_dim, self.user_hidden_dim, self.max_history) < 1:
            raise ValueError("tower dimensions and history length must be positive")
        if not 0 <= self.dropout < 1 or self.temperature <= 0:
            raise ValueError("invalid dropout or temperature")


class ItemTower(nn.Module):
    def __init__(self, feature_table: torch.Tensor, config: TowerConfig):
        super().__init__()
        if feature_table.ndim != 2 or feature_table.shape[0] < 2:
            raise ValueError("feature table must have padding row and articles")
        if not torch.all(feature_table[0] == 0):
            raise ValueError("feature table row zero must be padding")
        self.lookup = nn.Embedding.from_pretrained(feature_table.float(), freeze=True, padding_idx=0)
        self.mlp = nn.Sequential(nn.Linear(feature_table.shape[1], config.item_hidden_dim),
                                 nn.ReLU(), nn.Dropout(config.dropout),
                                 nn.Linear(config.item_hidden_dim, config.embedding_dim))

    def forward(self, indices: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.mlp(self.lookup(indices)), p=2, dim=-1)


class UserTower(nn.Module):
    def __init__(self, item_tower: ItemTower, config: TowerConfig):
        super().__init__()
        self.item_tower = item_tower  # shared weights, no second item encoder
        self.mlp = nn.Sequential(nn.Linear(config.embedding_dim, config.user_hidden_dim),
                                 nn.ReLU(), nn.Dropout(config.dropout),
                                 nn.Linear(config.user_hidden_dim, config.embedding_dim))

    def forward(self, history: torch.Tensor, history_mask: torch.Tensor) -> torch.Tensor:
        if history.shape != history_mask.shape or history.ndim != 2:
            raise ValueError("history and mask must have matching [batch, length] shapes")
        mask = history_mask.bool() & history.ne(0)
        encoded = self.item_tower(history)
        pooled = (encoded * mask.unsqueeze(-1)).sum(dim=1) / mask.sum(dim=1, keepdim=True).clamp_min(1)
        return F.normalize(self.mlp(pooled), p=2, dim=-1)


class TwoTowerModel(nn.Module):
    def __init__(self, feature_table: torch.Tensor, config: TowerConfig = TowerConfig()):
        super().__init__()
        self.config = config
        self.item_tower = ItemTower(feature_table, config)
        self.user_tower = UserTower(self.item_tower, config)

    @classmethod
    def from_feature_file(cls, path: Path, config: TowerConfig = TowerConfig()):
        # The compact .npy is memory-mapped while loaded, then copied once into
        # the model's frozen lookup. CPU and CUDA use the same torch module.
        matrix = np.load(path, mmap_mode="r")
        return cls(torch.from_numpy(np.asarray(matrix).copy()), config)

    def encode_items(self, article_indices: torch.Tensor) -> torch.Tensor:
        return self.item_tower(article_indices)

    def encode_users(self, history: torch.Tensor, history_mask: torch.Tensor) -> torch.Tensor:
        if history.shape[1] > self.config.max_history:
            raise ValueError("history exceeds configured maximum length")
        return self.user_tower(history, history_mask)

    def forward(self, history: torch.Tensor, history_mask: torch.Tensor,
                positive: torch.Tensor, negatives: torch.Tensor, negative_mask: torch.Tensor) -> torch.Tensor:
        if positive.ndim != 1 or negatives.ndim != 2 or negative_mask.shape != negatives.shape:
            raise ValueError("positive and negative tensors have invalid shapes")
        if history.shape[0] != positive.shape[0] or negatives.shape[0] != positive.shape[0]:
            raise ValueError("batch dimensions disagree")
        user = self.encode_users(history, history_mask)
        candidates = torch.cat((positive.unsqueeze(1), negatives), dim=1)
        item = self.encode_items(candidates)
        logits = torch.einsum("bd,bkd->bk", user, item) / self.config.temperature
        valid = torch.cat((torch.ones_like(positive, dtype=torch.bool).unsqueeze(1), negative_mask.bool()), dim=1)
        return logits.masked_fill(~valid, -1e9)

    def contrastive_loss(self, history, history_mask, positive, negatives, negative_mask):
        logits = self(history, history_mask, positive, negatives, negative_mask)
        return F.cross_entropy(logits, torch.zeros(len(positive), dtype=torch.long, device=positive.device))

    @property
    def trainable_parameters(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


class TwoTowerRetriever:
    """Brute-force inference interface for a future trained checkpoint.

    Empty or unavailable histories use the Phase 2A popularity fallback. This
    class does not fit a model or build a FAISS index.
    """
    def __init__(self, model: TwoTowerModel, article_ids: list[str], fallback: PopularityModel):
        if set(article_ids) != set(fallback.eligible):
            raise ValueError("catalogue and fallback eligibility differ")
        self.model, self.article_ids, self.fallback = model, article_ids, fallback
        self.eligible = fallback.eligible
        self.index = {nid: i + 1 for i, nid in enumerate(article_ids)}
        self.item_embeddings = None

    @torch.no_grad()
    def prepare_item_embeddings(self, *, batch_size: int = 1024):
        self.model.eval()
        device = next(self.model.parameters()).device
        pieces = []
        for start in range(1, len(self.article_ids) + 1, batch_size):
            indices = torch.arange(start, min(start + batch_size, len(self.article_ids) + 1), device=device)
            pieces.append(self.model.encode_items(indices))
        self.item_embeddings = torch.cat(pieces, dim=0)

    @torch.no_grad()
    def recommend_ids(self, history: list[str], k: int) -> list[str]:
        return self.recommend_batch([history], k)[0][0]

    @staticmethod
    def _top_indices(scores: np.ndarray, limit: int, ids: list[str]):
        limit = min(limit, len(scores))
        if limit == len(scores):
            chosen = np.arange(len(scores))
        else:
            candidate = np.argpartition(-scores, limit - 1)[:limit]
            threshold = scores[candidate].min()
            high = np.flatnonzero(scores > threshold)
            equal = np.flatnonzero(scores == threshold)
            if len(equal) > limit - len(high):
                equal = equal[np.argsort(np.asarray(ids)[equal])[:limit - len(high)]]
            chosen = np.concatenate((high, equal))
        return sorted(chosen, key=lambda i: (-float(scores[i]), ids[i]))

    @torch.no_grad()
    def recommend_batch(self, histories: list[list[str]], k: int, *, batch_size: int = 64):
        if k < 1 or batch_size < 1:
            raise ValueError("k and batch_size must be positive")
        self.model.eval()
        output, latencies = [], []
        for offset in range(0, len(histories), batch_size):
            block = histories[offset:offset + batch_size]
            start = perf_counter_ns()
            if self.item_embeddings is None and any(any(nid in self.index for nid in h[-self.model.config.max_history:]) for h in block):
                raise RuntimeError("prepare_item_embeddings after loading trained weights")
            device = next(self.model.parameters()).device
            width = max(1, max((min(len(h), self.model.config.max_history) for h in block), default=0))
            values = torch.zeros((len(block), width), dtype=torch.long, device=device)
            mask = torch.zeros_like(values, dtype=torch.bool)
            for i, history in enumerate(block):
                recent = history[-self.model.config.max_history:]
                for j, nid in enumerate(recent):
                    index = self.index.get(nid, 0)
                    values[i, j] = index
                    mask[i, j] = index != 0
            if mask.any():
                users = self.model.encode_users(values, mask)
                scores = (users @ self.item_embeddings.T).cpu().numpy()
            else:
                scores = None
            for i, history in enumerate(block):
                if not mask[i].any():
                    output.append(self.fallback.recommend_ids(history, k))
                    continue
                excluded = set(history)
                order = self._top_indices(scores[i], k + len(excluded), self.article_ids)
                output.append([self.article_ids[j] for j in order if self.article_ids[j] not in excluded][:k])
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            duration = (perf_counter_ns() - start) / 1_000_000 / len(block)
            latencies.extend([duration] * len(block))
        return output, latencies
