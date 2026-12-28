"""Phase 3B two-tower training with temporal-train-only optimization."""
from __future__ import annotations

import argparse
import json
import math
import re
import shutil
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import torch

from pulserank.neural_data import make_dataloader, prepare_training_examples
from pulserank.popularity import PopularityModel, load_artifact, load_eligible, load_titles
from pulserank.retrieval_eval import evaluate_retrieval
from pulserank.two_tower import TowerConfig, TwoTowerModel, TwoTowerRetriever


@dataclass
class TrainConfig:
    experiment: str = "base"
    epochs: int = 10
    batch_size: int = 128
    learning_rate: float = .001
    weight_decay: float = .01
    temperature: float = .1
    negatives_per_positive: int = 4
    max_history: int = 50
    embedding_dim: int = 64
    item_hidden_dim: int = 256
    user_hidden_dim: int = 128
    dropout: float = .1
    seed: int = 42
    validation_size: int = 1024
    patience: int = 2
    grad_clip: float = 1.0
    amp: bool = False
    device: str = "auto"
    num_workers: int = 0
    max_batches: int | None = None  # explicit compute-budget control for experiments

    def __post_init__(self):
        if not re.fullmatch(r"[a-z0-9_]+", self.experiment):
            raise ValueError("experiment name must use lowercase letters, digits or underscore")
        if not 1 <= self.epochs <= 10 or self.batch_size < 1 or self.negatives_per_positive < 1:
            raise ValueError("invalid epoch, batch or negative count")
        if self.max_history < 1 or self.validation_size < 1 or self.patience < 1 or self.grad_clip <= 0:
            raise ValueError("invalid history, validation or clipping setting")
        if self.learning_rate <= 0 or self.temperature <= 0 or self.max_batches is not None and self.max_batches < 1:
            raise ValueError("invalid learning rate, temperature or max_batches")
        TowerConfig(embedding_dim=self.embedding_dim, item_hidden_dim=self.item_hidden_dim,
                    user_hidden_dim=self.user_hidden_dim, dropout=self.dropout,
                    temperature=self.temperature, max_history=self.max_history)


def _device(name: str):
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    return torch.device(name)


def make_validation_subset(source: Path, target: Path, *, size: int, seed: int):
    """Deterministic whole-impression sample; candidate groups stay intact."""
    table = pq.read_table(source)
    n = len(table)
    selected = np.sort(np.random.default_rng(seed).choice(n, size=min(size, n), replace=False))
    target.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table.take(pa.array(selected)), target, compression="zstd")
    return len(selected)


def _save_checkpoint(path: Path, model, optimizer, scaler, epoch, best_metric, best_100, best_epoch, stale,
                     config: TrainConfig, effective_batch_size: int):
    state = {"model": model.state_dict(), "optimizer": optimizer.state_dict(), "scaler": scaler.state_dict(),
             "epoch": epoch, "best_metric": best_metric, "best_100": best_100,
             "best_epoch": best_epoch, "stale_epochs": stale,
             "config": asdict(config), "effective_batch_size": effective_batch_size,
             "article_features": "artifacts/two_tower/article_features.npy",
             "article_ids": "artifacts/two_tower/article_ids.json",
             "preprocessing": "artifacts/content",
             "validation_subset_seed": config.seed, "validation_subset_size": config.validation_size}
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    torch.save(state, temporary)
    temporary.replace(path)


def _load_checkpoint(path: Path, model, optimizer=None, scaler=None, *, device="cpu"):
    state = torch.load(path, map_location=device, weights_only=False)
    model.load_state_dict(state["model"])
    if optimizer is not None:
        optimizer.load_state_dict(state["optimizer"])
    if scaler is not None:
        scaler.load_state_dict(state["scaler"])
    return state


def load_trained_retriever(checkpoint: Path, feature_root: Path, popularity_root: Path,
                           processed: Path, *, device: str = "cpu") -> TwoTowerRetriever:
    """Load a local trusted checkpoint for deterministic inference."""
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    cfg = state["config"]
    tower = TowerConfig(embedding_dim=cfg["embedding_dim"], item_hidden_dim=cfg["item_hidden_dim"],
                        user_hidden_dim=cfg["user_hidden_dim"], dropout=cfg["dropout"],
                        temperature=cfg["temperature"], max_history=cfg["max_history"])
    model = TwoTowerModel.from_feature_file(feature_root / "article_features.npy", tower)
    model.load_state_dict(state["model"])
    model.to(_device(device)).eval()
    ids = json.loads((feature_root / "article_ids.json").read_text(encoding="utf-8"))
    eligible = load_eligible(processed / "temporal/article_eligibility.parquet")
    selection = json.loads(Path("reports/baselines/selection.json").read_text(encoding="utf-8"))
    counts, ctr = load_artifact(popularity_root)
    fallback = PopularityModel(selection["selected_strategy"], counts, ctr, eligible,
                               load_titles(processed / "train/news.parquet"), selection["selected_alpha"])
    retriever = TwoTowerRetriever(model, ids, fallback)
    retriever.prepare_item_embeddings()
    return retriever


def _plot_curves(log: pd.DataFrame, path: Path):
    if log.empty:
        return
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].plot(log.epoch, log.train_loss, marker="o")
    axes[0].set(xlabel="Epoch", ylabel="Contrastive loss", title="Training loss")
    axes[1].plot(log.epoch, log.validation_micro_all_recall_100, marker="o", label="R@100")
    axes[1].plot(log.epoch, log.validation_micro_all_recall_500, marker="o", label="R@500")
    axes[1].set(xlabel="Epoch", ylabel="Validation micro all-positive recall", title="Checkpoint metric")
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def train(config: TrainConfig, *, processed: Path = Path("data/processed"),
          feature_root: Path = Path("artifacts/two_tower"),
          popularity_root: Path = Path("artifacts/popularity"),
          artifact_root: Path = Path("artifacts/two_tower/training"),
          report_root: Path = Path("reports/neural"), resume: bool = False):
    device = _device(config.device)
    torch.manual_seed(config.seed)
    np.random.seed(config.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(config.seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    if device.type == "cpu":
        torch.set_num_threads(min(4, torch.get_num_threads()))
    exp_dir = artifact_root / config.experiment
    report = report_root / config.experiment
    exp_dir.mkdir(parents=True, exist_ok=True)
    report.mkdir(parents=True, exist_ok=True)
    split = json.loads((processed / "temporal/split_metadata.json").read_text(encoding="utf-8"))
    if split["chronology_violations"] or split["splits"]["train"]["timestamp_max"] >= split["validation_cutoff_first_impression"]:
        raise ValueError("invalid temporal training boundary")
    feature_meta = json.loads((feature_root / "feature_metadata.json").read_text(encoding="utf-8"))
    if feature_meta["text_dimensions"] != 128 or feature_meta["category_dimensions"] < 1:
        raise ValueError("Phase 3A compact article features are required")
    ids = json.loads((feature_root / "article_ids.json").read_text(encoding="utf-8"))
    eligible = load_eligible(processed / "temporal/article_eligibility.parquet")
    if set(ids) != set(eligible):
        raise ValueError("article table differs from fixed validation eligibility")
    config_path = exp_dir / "training_config.json"
    if resume:
        old = json.loads(config_path.read_text(encoding="utf-8"))
        for key, value in asdict(config).items():
            if key != "epochs" and old[key] != value:
                raise ValueError(f"resume configuration differs in {key}")
    else:
        if (exp_dir / "latest.pt").exists():
            raise FileExistsError(f"{exp_dir / 'latest.pt'} exists; use --resume or a new experiment name")
        config_path.write_text(json.dumps(asdict(config), indent=2) + "\n", encoding="utf-8")
        shutil.copyfile(feature_root / "article_ids.json", exp_dir / "article_ids.json")
    subset_path = exp_dir / "validation_subset.parquet"
    if not resume:
        subset_size = make_validation_subset(processed / "temporal/validation/impressions.parquet", subset_path,
                                             size=config.validation_size, seed=config.seed)
    else:
        subset_size = pq.ParquetFile(subset_path).metadata.num_rows
    if subset_size != min(config.validation_size, split["splits"]["validation"]["impressions"]):
        raise ValueError("validation subset size changed")
    tower_cfg = TowerConfig(embedding_dim=config.embedding_dim, item_hidden_dim=config.item_hidden_dim,
                            user_hidden_dim=config.user_hidden_dim, dropout=config.dropout,
                            temperature=config.temperature, max_history=config.max_history)
    model = TwoTowerModel.from_feature_file(feature_root / "article_features.npy", tower_cfg).to(device)
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),
                                  lr=config.learning_rate, weight_decay=config.weight_decay)
    use_amp = config.amp and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    best_metric, best_100, best_epoch, stale, start_epoch, effective_batch = -1.0, -1.0, 0, 0, 1, config.batch_size
    if resume:
        state = _load_checkpoint(exp_dir / "latest.pt", model, optimizer, scaler, device=device)
        best_metric, best_100, best_epoch = state["best_metric"], state.get("best_100", -1.0), state["best_epoch"]
        stale, start_epoch, effective_batch = state["stale_epochs"], state["epoch"] + 1, state["effective_batch_size"]
        if stale >= config.patience:
            raise ValueError("run already reached early stopping; use a new experiment for further training")
    else:
        _save_checkpoint(exp_dir / "latest.pt", model, optimizer, scaler, 0, best_metric, best_100, best_epoch, stale, config, effective_batch)
    selection = json.loads(Path("reports/baselines/selection.json").read_text(encoding="utf-8"))
    counts, ctr = load_artifact(popularity_root)
    fallback = PopularityModel(selection["selected_strategy"], counts, ctr, eligible,
                               load_titles(processed / "train/news.parquet"), selection["selected_alpha"])
    log_path = report / "training_log.csv"
    records = pd.read_csv(log_path).to_dict("records") if resume and log_path.exists() else []
    for epoch in range(start_epoch, config.epochs + 1):
        epoch_start = time.perf_counter()
        torch.manual_seed(config.seed + epoch)
        np.random.seed(config.seed + epoch)
        if device.type == "cuda":
            torch.cuda.manual_seed_all(config.seed + epoch)
            torch.cuda.reset_peak_memory_stats(device)
        epoch_dir = exp_dir / f"sampled_epoch_{epoch}"
        example_stats = prepare_training_examples(processed / "temporal/train/impressions.parquet",
                                                  feature_root, epoch_dir, max_history=config.max_history,
                                                  negatives_per_positive=config.negatives_per_positive,
                                                  seed=config.seed + epoch)
        preparation_seconds = time.perf_counter() - epoch_start
        while True:
            loader = make_dataloader(epoch_dir, batch_size=effective_batch, shuffle=True,
                                     seed=config.seed + epoch, num_workers=config.num_workers)
            model.train()
            start = time.perf_counter()
            loss_sum = pos_sum = neg_sum = grad_sum = 0.0
            pos_count = neg_count = steps = 0
            max_grad = 0.0
            try:
                for batch in loader:
                    if config.max_batches is not None and steps >= config.max_batches:
                        break
                    batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
                    optimizer.zero_grad(set_to_none=True)
                    with torch.autocast(device_type=device.type, enabled=use_amp):
                        logits = model(batch["history"], batch["history_mask"], batch["positive"],
                                       batch["negatives"], batch["negative_mask"])
                        loss = torch.nn.functional.cross_entropy(logits,
                                            torch.zeros(len(batch["positive"]), dtype=torch.long, device=device))
                    if not torch.isfinite(loss):
                        raise FloatingPointError("NaN/Inf training loss")
                    scaler.scale(loss).backward()
                    scaler.unscale_(optimizer)
                    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip)
                    if not torch.isfinite(norm):
                        raise FloatingPointError("NaN/Inf gradient norm")
                    scaler.step(optimizer)
                    scaler.update()
                    valid_neg = batch["negative_mask"]
                    pos_sum += float((logits[:, 0].detach() * config.temperature).sum())
                    pos_count += len(batch["positive"])
                    neg_sum += float((logits[:, 1:].detach() * config.temperature)[valid_neg].sum())
                    neg_count += int(valid_neg.sum())
                    loss_sum += loss.item() * len(batch["positive"])
                    grad_sum += float(norm)
                    max_grad = max(max_grad, float(norm))
                    steps += 1
                break
            except torch.cuda.OutOfMemoryError:
                if device.type != "cuda" or effective_batch == 1:
                    raise
                torch.cuda.empty_cache()
                effective_batch = max(1, effective_batch // 2)
                _load_checkpoint(exp_dir / "latest.pt", model, optimizer, scaler, device=device)
                torch.manual_seed(config.seed + epoch)
                torch.cuda.manual_seed_all(config.seed + epoch)
        duration = time.perf_counter() - start
        seen = pos_count
        if not seen:
            raise ValueError("training epoch had no examples")
        validation_start = time.perf_counter()
        retriever = TwoTowerRetriever(model, ids, fallback)
        retriever.prepare_item_embeddings(batch_size=1024 if device.type == "cuda" else 512)
        validation = evaluate_retrieval(subset_path, retriever, ks=(100, 500))
        validation_seconds = time.perf_counter() - validation_start
        metrics = {r["k"]: r for r in validation["rows"]}
        metric, metric100 = metrics[500]["micro_recall_all"], metrics[100]["micro_recall_all"]
        better = metric > best_metric or (metric == best_metric and metric100 > best_100)
        if better:
            best_metric, best_100, best_epoch, stale = metric, metric100, epoch, 0
            _save_checkpoint(exp_dir / "best.pt", model, optimizer, scaler, epoch, best_metric, best_100, best_epoch, stale, config, effective_batch)
            np.save(exp_dir / "best_article_embeddings.npy", retriever.item_embeddings.detach().cpu().numpy().astype(np.float32))
        else:
            stale += 1
        _save_checkpoint(exp_dir / "latest.pt", model, optimizer, scaler, epoch, best_metric, best_100, best_epoch, stale, config, effective_batch)
        with torch.no_grad():
            sample = retriever.item_embeddings[:min(256, len(ids))]
            pairwise = sample @ sample.T
            off_diag = pairwise[~torch.eye(len(sample), device=sample.device, dtype=torch.bool)]
            collapse_mean = float(off_diag.mean())
            collapse_std = float(off_diag.std())
        row = {"epoch": epoch, "train_loss": loss_sum / seen, "duration_seconds": duration,
               "data_preparation_seconds": preparation_seconds,
               "validation_seconds": validation_seconds,
               "total_epoch_seconds": time.perf_counter() - epoch_start,
               "training_steps": steps, "training_examples_seen": seen,
               "learning_rate": optimizer.param_groups[0]["lr"], "gradient_norm_mean": grad_sum / steps,
               "gradient_norm_max": max_grad, "positive_similarity_mean": pos_sum / pos_count,
               "negative_similarity_mean": neg_sum / neg_count if neg_count else None,
               "validation_micro_all_recall_100": metric100,
               "validation_micro_all_recall_500": metric,
               "validation_micro_eligible_recall_100": metrics[100]["micro_recall_eligible"],
               "validation_micro_eligible_recall_500": metrics[500]["micro_recall_eligible"],
               "validation_all_positives": metrics[500]["all_positives"],
               "validation_eligible_positives": metrics[500]["eligible_positives"],
               "validation_catalogue_coverage_500": metrics[500]["catalogue_coverage"],
               "item_pair_similarity_mean": collapse_mean, "item_pair_similarity_std": collapse_std,
               "embedding_collapse_warning": collapse_mean > .95 or collapse_std < .01,
               "gpu_peak_allocated_mib": torch.cuda.max_memory_allocated(device) / 1024**2 if device.type == "cuda" else None,
               "effective_batch_size": effective_batch, "sampled_negatives": example_stats["sampled_negatives"],
               "best_checkpoint": better}
        records.append(row)
        pd.DataFrame(records).to_csv(log_path, index=False)
        _plot_curves(pd.DataFrame(records), report / "training_curves.png")
        (report / "latest_epoch.json").write_text(json.dumps(row, indent=2) + "\n", encoding="utf-8")
        print(json.dumps({"experiment": config.experiment, **row}), flush=True)
        if stale >= config.patience:
            break
    summary = {"experiment": config.experiment, "best_epoch": best_epoch,
               "best_validation_micro_all_recall_500": best_metric,
               "best_validation_micro_all_recall_100": best_100,
               "epochs_completed": len(records), "device": str(device), "amp_used": use_amp,
               "configured_max_epochs": config.epochs,
               "stopped_early": stale >= config.patience and len(records) < config.epochs,
               "stop_reason": "patience exhausted" if stale >= config.patience else "epoch limit reached",
               "validation_subset_size": subset_size, "validation_subset_seed": config.seed,
               "checkpoint_selection": "validation subset micro all-positive Recall@500, then Recall@100; never training loss",
               "full_validation_evaluated": False, "final_test_evaluated": False}
    (report / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", default="base")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=.001)
    parser.add_argument("--temperature", type=float, default=.1)
    parser.add_argument("--negatives", type=int, default=4)
    parser.add_argument("--max-history", type=int, default=50)
    parser.add_argument("--embedding-dim", type=int, default=64)
    parser.add_argument("--item-hidden-dim", type=int, default=256)
    parser.add_argument("--user-hidden-dim", type=int, default=128)
    parser.add_argument("--dropout", type=float, default=.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--validation-size", type=int, default=1024)
    parser.add_argument("--patience", type=int, default=2)
    parser.add_argument("--max-batches", type=int)
    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"))
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    config = TrainConfig(experiment=args.experiment, epochs=args.epochs, batch_size=args.batch_size,
                         learning_rate=args.learning_rate, temperature=args.temperature,
                         negatives_per_positive=args.negatives, max_history=args.max_history,
                         embedding_dim=args.embedding_dim, item_hidden_dim=args.item_hidden_dim,
                         user_hidden_dim=args.user_hidden_dim, dropout=args.dropout,
                         seed=args.seed, validation_size=args.validation_size, patience=args.patience,
                         max_batches=args.max_batches, amp=args.amp, device=args.device)
    print(json.dumps(train(config, resume=args.resume), indent=2))


if __name__ == "__main__":
    main()
