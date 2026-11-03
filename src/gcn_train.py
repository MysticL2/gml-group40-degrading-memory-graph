"""Training and validation utilities for the memory-state GCN."""

import os
import random
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from torch_geometric.loader import DataLoader

from gcn_metrics import evaluate_logits, primary_score


@dataclass(frozen=True)
class TrainingConfig:
    max_epochs: int = 300
    batch_size: int = 5
    learning_rate: float = 1e-3
    weight_decay: float = 5e-4
    patience: int = 30
    min_delta: float = 0.0
    seed: int = 0

    def validate(self):
        if self.max_epochs <= 0:
            raise ValueError("max_epochs must be positive")
        if self.batch_size <= 0:
            raise ValueError("batch_size must be positive")
        if self.learning_rate <= 0:
            raise ValueError("learning_rate must be positive")
        if self.weight_decay < 0:
            raise ValueError("weight_decay cannot be negative")
        if self.patience <= 0:
            raise ValueError("patience must be positive")
        if self.min_delta < 0:
            raise ValueError("min_delta cannot be negative")


def set_random_seed(seed):
    """Seed Python, NumPy, and PyTorch for reproducible runs."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def class_weights(training_graphs, num_classes=3):
    """Inverse-frequency class weights calculated from training labels only."""
    if not training_graphs:
        raise ValueError("at least one training graph is required")

    labels = torch.cat([data.y.detach().cpu().to(torch.long) for data in training_graphs])
    if labels.numel() == 0:
        raise ValueError("training graphs contain no labels")
    if labels.min() < 0 or labels.max() >= num_classes:
        raise ValueError(f"training labels must be between 0 and {num_classes - 1}")

    counts = torch.bincount(labels, minlength=num_classes).to(torch.float32)
    weights = counts.sum() / (num_classes * counts.clamp_min(1))
    weights[counts == 0] = 0.0
    return weights


def train_epoch(model, loader, optimizer, criterion, device):
    """Run one optimisation epoch and return mean loss per node."""
    model.train()
    loss_sum = 0.0
    node_count = 0

    for batch in loader:
        batch = batch.to(device)
        optimizer.zero_grad()
        logits = model(batch.x, batch.edge_index)
        loss = criterion(logits, batch.y)
        loss.backward()
        optimizer.step()

        loss_sum += loss.item() * batch.num_nodes
        node_count += batch.num_nodes

    if node_count == 0:
        raise ValueError("training loader produced no nodes")
    return loss_sum / node_count


@torch.no_grad()
def evaluate_loader(model, loader, criterion, device):
    """Evaluate a loader and return pooled loss and classification metrics."""
    model.eval()
    loss_sum = 0.0
    node_count = 0
    logits_parts = []
    target_parts = []
    revealed_parts = []

    for batch in loader:
        batch = batch.to(device)
        logits = model(batch.x, batch.edge_index)
        loss = criterion(logits, batch.y)

        loss_sum += loss.item() * batch.num_nodes
        node_count += batch.num_nodes
        logits_parts.append(logits.detach().cpu())
        target_parts.append(batch.y.detach().cpu())
        revealed_parts.append(batch.revealed.detach().cpu())

    if node_count == 0:
        raise ValueError("evaluation loader produced no nodes")

    metrics = evaluate_logits(
        torch.cat(logits_parts),
        torch.cat(target_parts),
        torch.cat(revealed_parts),
    )
    return {"loss": loss_sum / node_count, "metrics": metrics}


def _save_checkpoint(path, payload):
    """Write a checkpoint atomically so interruption cannot leave a partial file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    torch.save(payload, temporary)
    os.replace(temporary, path)


def fit(model, training_graphs, validation_graphs, checkpoint_path, config=None, device="cpu"):
    """Train with weighted loss, validation checkpointing, and early stopping.

    Test graphs are intentionally not accepted by this function. Hyperparameter
    selection and checkpointing use validation unrevealed macro-F1 only.
    The best checkpoint is restored into ``model`` before returning.
    """
    config = config or TrainingConfig()
    config.validate()
    if not training_graphs:
        raise ValueError("training_graphs cannot be empty")
    if not validation_graphs:
        raise ValueError("validation_graphs cannot be empty")

    set_random_seed(config.seed)
    device = torch.device(device)
    model.to(device)

    generator = torch.Generator().manual_seed(config.seed)
    train_loader = DataLoader(
        training_graphs,
        batch_size=config.batch_size,
        shuffle=True,
        generator=generator,
    )
    validation_loader = DataLoader(
        validation_graphs,
        batch_size=config.batch_size,
        shuffle=False,
    )

    weights = class_weights(training_graphs).to(device)
    criterion = torch.nn.CrossEntropyLoss(weight=weights)
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )

    best_score = float("-inf")
    best_epoch = None
    epochs_without_improvement = 0
    history = []

    for epoch in range(1, config.max_epochs + 1):
        training_loss = train_epoch(model, train_loader, optimizer, criterion, device)
        validation = evaluate_loader(model, validation_loader, criterion, device)
        score = primary_score(validation["metrics"])

        history.append(
            {
                "epoch": epoch,
                "train_loss": float(training_loss),
                "val_loss": float(validation["loss"]),
                "val_unrevealed_macro_f1": float(score),
            }
        )

        if score > best_score + config.min_delta:
            best_score = score
            best_epoch = epoch
            epochs_without_improvement = 0
            _save_checkpoint(
                checkpoint_path,
                {
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "epoch": epoch,
                    "validation_score": float(score),
                    "class_weights": weights.detach().cpu(),
                    "config": asdict(config),
                },
            )
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= config.patience:
                break

    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    return {
        "best_epoch": best_epoch,
        "best_validation_score": float(best_score),
        "epochs_ran": len(history),
        "history": history,
        "class_weights": weights.detach().cpu().tolist(),
        "checkpoint_path": str(checkpoint_path),
    }
