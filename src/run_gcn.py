"""Train and evaluate the GCN on simulated damage to Calvin's memory graph.

This command targets the interface of ``simulate.py`` and ``retold.py`` from
the simulator branch. Until those files are merged, the module's helper
functions and ``--help`` remain usable, but a full experiment cannot run.

Example:
    python src/run_gcn.py
    python src/run_gcn.py --random-damage --output-dir outputs/gcn/random
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch_geometric.loader import DataLoader

from gcn_data import NUM_NODE_FEATURES, make_splits
from gcn_metrics import primary_score
from gcn_model import MemoryGCN
from gcn_train import (
    TrainingConfig,
    class_weights,
    evaluate_loader,
    fit,
)


def parse_args(args=None):
    parser = argparse.ArgumentParser(
        description="Train a two-layer GCN on simulated Calvin memory damage."
    )
    parser.add_argument("--runs", type=int, default=50, help="total simulator seeds")
    parser.add_argument("--first-simulator-seed", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--batch-size", type=int, default=5)
    parser.add_argument("--hidden-dim", type=int, default=64)
    parser.add_argument("--dropout", type=float, default=0.5)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=5e-4)
    parser.add_argument("--patience", type=int, default=30)
    parser.add_argument("--model-seed", type=int, default=0)
    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda"),
        default="auto",
        help="auto uses CUDA when available",
    )
    parser.add_argument(
        "--random-damage",
        action="store_true",
        help="use random instead of newest-first damage seeds",
    )
    parser.add_argument("--output-dir", default="outputs/gcn/default")
    return parser.parse_args(args)


def resolve_device(requested):
    if requested == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    return requested


def graph_seeds(graphs):
    """Extract ordinary integer simulator seeds from PyG graphs."""
    return [int(data.seed.reshape(-1)[0].item()) for data in graphs]


def summarise_scores(values):
    """Return JSON-safe mean and standard deviation for per-run scores."""
    if not values:
        raise ValueError("at least one score is required")
    values = np.asarray(values, dtype=float)
    return {
        "mean": float(values.mean()),
        "std": float(values.std(ddof=1)) if len(values) > 1 else 0.0,
        "values": values.tolist(),
    }


def evaluate_test_graphs(model, graphs, criterion, batch_size, device):
    """Evaluate the untouched test set both pooled and one run at a time."""
    if not graphs:
        raise ValueError("at least one test graph is required")

    pooled_loader = DataLoader(graphs, batch_size=batch_size, shuffle=False)
    pooled = evaluate_loader(model, pooled_loader, criterion, torch.device(device))

    per_run = []
    for graph in graphs:
        loader = DataLoader([graph], batch_size=1, shuffle=False)
        result = evaluate_loader(model, loader, criterion, torch.device(device))
        per_run.append(
            {
                "seed": graph_seeds([graph])[0],
                "loss": result["loss"],
                "unrevealed_macro_f1": primary_score(result["metrics"]),
            }
        )

    return {
        "pooled": pooled,
        "per_run": per_run,
        "unrevealed_macro_f1_across_runs": summarise_scores(
            [entry["unrevealed_macro_f1"] for entry in per_run]
        ),
    }


def main(cli_args=None):
    args = parse_args(cli_args)
    if args.runs < 5:
        raise ValueError("--runs must be at least 5 for a useful 60/20/20 split")

    # These imports are local so development and unit tests do not depend on
    # the simulator branch before it is merged.
    from load_graph import load_graph
    from retold import add_retold

    device = resolve_device(args.device)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = output_dir / "best_model.pt"
    metrics_path = output_dir / "metrics.json"

    print("Loading Calvin's healthy graph ...")
    graph = add_retold(load_graph("Calvin", "conv-50"))
    simulation_settings = {"seeds_by": "random"} if args.random_damage else {}

    print(f"Generating {args.runs} simulated patients ...")
    datasets = make_splits(
        graph,
        n_runs=args.runs,
        first_seed=args.first_simulator_seed,
        **simulation_settings,
    )
    print(
        "Split:",
        ", ".join(f"{name}={len(items)}" for name, items in datasets.items()),
    )

    model = MemoryGCN(
        input_dim=NUM_NODE_FEATURES,
        hidden_dim=args.hidden_dim,
        dropout=args.dropout,
    )
    config = TrainingConfig(
        max_epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        patience=args.patience,
        seed=args.model_seed,
    )

    print(f"Training on {device} ...")
    training = fit(
        model,
        datasets["train"],
        datasets["val"],
        checkpoint_path,
        config=config,
        device=device,
    )

    # Test labels are first used here, after training and checkpoint selection.
    weights = class_weights(datasets["train"]).to(device)
    criterion = torch.nn.CrossEntropyLoss(weight=weights)
    testing = evaluate_test_graphs(
        model,
        datasets["test"],
        criterion,
        batch_size=args.batch_size,
        device=device,
    )

    result = {
        "experiment": {
            "person": "Calvin",
            "conversation": "conv-50",
            "damage": "random" if args.random_damage else "age",
            "device": device,
            "num_node_features": NUM_NODE_FEATURES,
            "hidden_dim": args.hidden_dim,
            "dropout": args.dropout,
        },
        "split": {name: graph_seeds(items) for name, items in datasets.items()},
        "training": training,
        "test": testing,
    }
    with metrics_path.open("w", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2)

    score = testing["unrevealed_macro_f1_across_runs"]
    print(
        f"Best validation epoch: {training['best_epoch']} "
        f"(macro-F1 {training['best_validation_score']:.3f})"
    )
    print(
        f"Test unrevealed macro-F1: {score['mean']:.3f} +/- {score['std']:.3f}"
    )
    print("Saved checkpoint:", checkpoint_path)
    print("Saved metrics:", metrics_path)
    return result


if __name__ == "__main__":
    main()
