"""Train and evaluate a graph network on simulated damage to Calvin's memory graph.

Two models: "gcn" (GCN layers, which average a memory with its neighbours) and "sage" (GraphSAGE
layers, which keep a memory's own features apart from its neighbours').

The whole experiment is repeated over several seed blocks. Block k uses simulated patients
``first_simulator_seed + k * block_step`` onwards (for example 0-49, 1000-1049, ...), split
60/20/20 into train, validation and test patients. Results are reported as mean +/- standard
deviation over the blocks, and one row per block is appended to ``results/task_a.csv``.

Example:
    python src/run_gcn.py                      # leak 0.3, 5 blocks
    python src/run_gcn.py --leak 0.6
    python src/run_gcn.py --random-damage
    python src/run_gcn.py --model sage
"""

import argparse
import csv
import json
import subprocess
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from torch_geometric.loader import DataLoader

from gcn_data import NUM_NODE_FEATURES, make_splits
from gcn_metrics import CLASS_NAMES, primary_score
from gcn_model import MemoryGCN, MemorySAGE
from gcn_train import (
    TrainingConfig,
    class_weights,
    evaluate_loader,
    fit,
    set_random_seed,
)
from simulator import SEVERITY


MODELS = {"gcn": MemoryGCN, "sage": MemorySAGE}
SUBSETS = ("unrevealed", "revealed", "all")
# column names use the plan's words: observed memories are the ones with revealed recall tries
SUBSET_COLUMN = {"unrevealed": "unobserved", "revealed": "observed", "all": "all"}
RESULT_COLUMNS = (
    "date",
    "commit",
    "model",
    "person",
    "damage",
    "leak",
    "runs",
    "first_seed",
    "model_seed",
    "hidden_dim",
    "dropout",
    "learning_rate",
    "best_epoch",
    "val_unobserved_macro_f1",
    *(
        f"{SUBSET_COLUMN[subset]}_{metric}"
        for subset in SUBSETS
        for metric in (
            "macro_f1",
            "balanced_accuracy",
            "accuracy",
            *(f"recall_{name}" for name in CLASS_NAMES),
        )
    ),
    *(f"unobserved_macro_f1_{severity}" for severity in SEVERITY),
)


def parse_args(args=None):
    parser = argparse.ArgumentParser(
        description="Train a two-layer graph network on simulated Calvin memory damage."
    )
    parser.add_argument("--model", choices=tuple(MODELS), default="gcn")
    parser.add_argument("--runs", type=int, default=50, help="simulator seeds per block")
    parser.add_argument("--first-simulator-seed", type=int, default=0)
    parser.add_argument("--blocks", type=int, default=5, help="seed blocks to repeat over")
    parser.add_argument(
        "--block-step",
        type=int,
        default=1000,
        help="distance between the first seeds of two blocks",
    )
    parser.add_argument(
        "--leak",
        type=float,
        default=0.3,
        help="how strongly damage spreads along links (report 0.3 and 0.6)",
    )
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
        help="shuffle final damage across memories for the random control",
    )
    parser.add_argument("--output-dir", default="outputs/gcn")
    parser.add_argument(
        "--results",
        default="results/task_a.csv",
        help="CSV that gets one row per block appended",
    )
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
    """Evaluate the untouched test set pooled, per severity, and one run at a time."""
    if not graphs:
        raise ValueError("at least one test graph is required")

    def pooled(selection):
        loader = DataLoader(selection, batch_size=batch_size, shuffle=False)
        return evaluate_loader(model, loader, criterion, torch.device(device))

    severities = list(dict.fromkeys(getattr(graph, "severity", None) for graph in graphs))
    by_severity = {
        str(severity): pooled(
            [graph for graph in graphs if getattr(graph, "severity", None) == severity]
        )
        for severity in severities
    }

    per_run = []
    for graph in graphs:
        result = pooled([graph])
        per_run.append(
            {
                "seed": graph_seeds([graph])[0],
                "severity": getattr(graph, "severity", None),
                "loss": result["loss"],
                "unrevealed_macro_f1": primary_score(result["metrics"]),
            }
        )

    return {
        "pooled": pooled(graphs),
        "by_severity": by_severity,
        "per_run": per_run,
        "unrevealed_macro_f1_across_runs": summarise_scores(
            [entry["unrevealed_macro_f1"] for entry in per_run]
        ),
    }


def run_block(graph, args, first_seed, device, output_dir):
    """Run the whole experiment on one seed block and return its result."""
    datasets = make_splits(
        graph,
        n_runs=args.runs,
        first_seed=first_seed,
        leak=args.leak,
        shuffle_damage=args.random_damage,
    )

    # Seed before the model is built, so its starting weights are the same every time.
    set_random_seed(args.model_seed)
    model = MODELS[args.model](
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
    training = fit(
        model,
        datasets["train"],
        datasets["val"],
        output_dir / "best_model.pt",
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
    return {
        "first_seed": first_seed,
        "split": {
            name: {
                "patient_seeds": sorted(set(graph_seeds(items))),
                "num_graphs": len(items),
            }
            for name, items in datasets.items()
        },
        "training": training,
        "test": testing,
    }


def code_version():
    """The current commit, marked dirty when tracked files have uncommitted changes."""
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        dirty = subprocess.run(["git", "diff", "--quiet", "HEAD"]).returncode != 0
    except (OSError, subprocess.CalledProcessError):
        return "unknown"
    return commit + ("-dirty" if dirty else "")


def result_row(args, block, date, commit):
    """Flatten one block's result into a row of RESULT_COLUMNS."""
    metrics = block["test"]["pooled"]["metrics"]
    row = {
        "date": date,
        "commit": commit,
        "model": args.model,
        "person": "Calvin",
        "damage": "random" if args.random_damage else "age",
        "leak": args.leak,
        "runs": args.runs,
        "first_seed": block["first_seed"],
        "model_seed": args.model_seed,
        "hidden_dim": args.hidden_dim,
        "dropout": args.dropout,
        "learning_rate": args.learning_rate,
        "best_epoch": block["training"]["best_epoch"],
        "val_unobserved_macro_f1": block["training"]["best_validation_score"],
    }
    for subset in SUBSETS:
        prefix = SUBSET_COLUMN[subset]
        report = metrics[subset]
        row[f"{prefix}_macro_f1"] = report["macro_f1"]
        row[f"{prefix}_balanced_accuracy"] = report["balanced_accuracy"]
        row[f"{prefix}_accuracy"] = report["accuracy"]
        for name in CLASS_NAMES:
            row[f"{prefix}_recall_{name}"] = report["per_class"][name]["recall"]
    for severity in SEVERITY:
        result = block["test"]["by_severity"].get(severity)
        row[f"unobserved_macro_f1_{severity}"] = (
            primary_score(result["metrics"]) if result else None
        )
    return row


def append_rows(path, rows, columns=RESULT_COLUMNS):
    """Append rows to a results CSV, writing the header when the file is new."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    new_file = not path.exists() or path.stat().st_size == 0
    if not new_file:
        with path.open(newline="", encoding="utf-8") as stream:
            header = next(csv.reader(stream), [])
        if tuple(header) != tuple(columns):
            raise ValueError(
                f"{path} has different columns; move it aside or pass --results"
            )
    with path.open("a", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        if new_file:
            writer.writeheader()
        writer.writerows(rows)


def print_report(args, blocks, rows):
    """Print each block, then mean +/- std over blocks and the summed confusion matrix."""
    def mean_std(column):
        values = [row[column] for row in rows if row[column] is not None]
        summary = summarise_scores(values)
        return f"{summary['mean']:.3f} +/- {summary['std']:.3f}"

    print()
    for row in rows:
        print(
            f"Block {row['first_seed']:>6}: best epoch {row['best_epoch']:>3}, "
            f"test macro-F1 unobserved {row['unobserved_macro_f1']:.3f}, "
            f"observed {row['observed_macro_f1']:.3f}"
        )

    print(f"\nTest patients, mean +/- std over {len(rows)} blocks:")
    print(f"{'':<20}" + "".join(f"{SUBSET_COLUMN[s]:>18}" for s in SUBSETS))
    metrics = [
        ("macro-F1", "macro_f1"),
        ("balanced accuracy", "balanced_accuracy"),
        ("accuracy", "accuracy"),
        *((f"recall {name}", f"recall_{name}") for name in CLASS_NAMES),
    ]
    for label, metric in metrics:
        print(
            f"{label:<20}"
            + "".join(
                f"{mean_std(f'{SUBSET_COLUMN[s]}_{metric}'):>18}" for s in SUBSETS
            )
        )
    print(
        "Unobserved macro-F1 by severity: "
        + ", ".join(
            f"{severity} {mean_std(f'unobserved_macro_f1_{severity}')}"
            for severity in SEVERITY
        )
    )

    matrix = np.sum(
        [block["test"]["pooled"]["metrics"]["unrevealed"]["confusion_matrix"] for block in blocks],
        axis=0,
    )
    print("\nUnobserved confusion matrix, summed over blocks (rows true, columns predicted):")
    print(f"{'':<12}" + "".join(f"{name:>12}" for name in CLASS_NAMES))
    for name, counts in zip(CLASS_NAMES, matrix):
        print(f"{name:<12}" + "".join(f"{int(count):>12}" for count in counts))


def main(cli_args=None):
    args = parse_args(cli_args)
    if args.runs < 5:
        raise ValueError("--runs must be at least 5 for a useful 60/20/20 split")
    if args.blocks < 1:
        raise ValueError("--blocks must be at least 1")
    if args.blocks > 1 and args.block_step < args.runs:
        raise ValueError("--block-step must be at least --runs so blocks do not share patients")

    from adapter import load_frozen

    device = resolve_device(args.device)
    damage = "random" if args.random_damage else "age"
    experiment_dir = Path(args.output_dir) / f"{args.model}_{damage}_leak{args.leak}"

    print("Loading Calvin's frozen healthy graph ...")
    graph = load_frozen("Calvin", "conv-50")

    first_seeds = [
        args.first_simulator_seed + index * args.block_step for index in range(args.blocks)
    ]
    blocks = []
    for first_seed in first_seeds:
        print(
            f"Block {first_seed}: {args.runs} patients x 3 severities, leak {args.leak}, "
            f"{damage} damage, training {args.model} on {device} ..."
        )
        output_dir = experiment_dir / f"block{first_seed}"
        output_dir.mkdir(parents=True, exist_ok=True)
        block = run_block(graph, args, first_seed, device, output_dir)
        with (output_dir / "metrics.json").open("w", encoding="utf-8") as stream:
            json.dump({"experiment": vars(args), **block}, stream, indent=2)
        blocks.append(block)

    date = datetime.now().isoformat(timespec="seconds")
    commit = code_version()
    rows = [result_row(args, block, date, commit) for block in blocks]
    append_rows(args.results, rows)
    print_report(args, blocks, rows)
    print("\nSaved checkpoints and metrics in:", experiment_dir)
    print("Appended", len(rows), "rows to:", args.results)
    return {"blocks": blocks, "rows": rows}


if __name__ == "__main__":
    main()
