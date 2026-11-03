"""Tune the task 1 model on the validation patients only.

Every combination of GRID is trained on the training patients of each seed block and scored on
that block's validation patients (macro-F1 on unobserved memories, the score training already
stops on). Test patients are generated with the split but never evaluated here: the chosen
setting is tested once afterwards, with run_gcn.py. One row per (setting, block) is appended to
``results/tuning_task1.csv``.

Example:
    python src/tune_gcn.py                     # GraphSAGE, leak 0.3, 5 blocks
"""

import argparse
import itertools
import tempfile
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from torch_geometric.loader import DataLoader

from gcn_data import NUM_NODE_FEATURES, make_splits
from gcn_train import TrainingConfig, class_weights, evaluate_loader, fit, set_random_seed
from run_gcn import MODELS, append_rows, code_version, resolve_device


GRID = {
    "hidden_dim": (64, 128),
    "dropout": (0.2, 0.5),
    "learning_rate": (1e-3, 3e-3),
    "weight_decay": (5e-4, 5e-3),
}
RESULT_COLUMNS = (
    "date",
    "commit",
    "model",
    "leak",
    "first_seed",
    *GRID,
    "best_epoch",
    "val_unobserved_macro_f1",
    "val_unobserved_recall_hard",
    "val_unobserved_precision_hard",
)


def parse_args(args=None):
    parser = argparse.ArgumentParser(description="Tune the task 1 model on validation patients.")
    parser.add_argument("--model", choices=tuple(MODELS), default="sage")
    parser.add_argument("--runs", type=int, default=50, help="simulator seeds per block")
    parser.add_argument("--first-simulator-seed", type=int, default=0)
    parser.add_argument("--blocks", type=int, default=5)
    parser.add_argument("--block-step", type=int, default=1000)
    parser.add_argument("--leak", type=float, default=0.3)
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--batch-size", type=int, default=5)
    parser.add_argument("--patience", type=int, default=30)
    parser.add_argument("--model-seed", type=int, default=0)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--results", default="results/tuning_task1.csv")
    return parser.parse_args(args)


def settings_grid():
    """Every combination of GRID, as a list of dicts."""
    return [dict(zip(GRID, values)) for values in itertools.product(*GRID.values())]


def validate_setting(datasets, settings, args, device):
    """Train one setting on a block's training patients; score it on its validation patients."""
    set_random_seed(args.model_seed)
    model = MODELS[args.model](
        input_dim=NUM_NODE_FEATURES,
        hidden_dim=settings["hidden_dim"],
        dropout=settings["dropout"],
    )
    config = TrainingConfig(
        max_epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=settings["learning_rate"],
        weight_decay=settings["weight_decay"],
        patience=args.patience,
        seed=args.model_seed,
    )
    with tempfile.TemporaryDirectory() as folder:
        training = fit(
            model, datasets["train"], datasets["val"], Path(folder) / "model.pt",
            config=config, device=device,
        )
    criterion = torch.nn.CrossEntropyLoss(weight=class_weights(datasets["train"]).to(device))
    loader = DataLoader(datasets["val"], batch_size=args.batch_size, shuffle=False)
    unobserved = evaluate_loader(model, loader, criterion, torch.device(device))["metrics"][
        "unrevealed"
    ]
    return {
        "best_epoch": training["best_epoch"],
        "val_unobserved_macro_f1": unobserved["macro_f1"],
        "val_unobserved_recall_hard": unobserved["per_class"]["hard"]["recall"],
        "val_unobserved_precision_hard": unobserved["per_class"]["hard"]["precision"],
    }


def print_ranking(rows):
    """Print every setting by its mean validation macro-F1 over the blocks, best first."""
    by_setting = {}
    for row in rows:
        by_setting.setdefault(tuple(row[name] for name in GRID), []).append(row)
    summary = []
    for key, group in by_setting.items():
        def mean(column):
            return float(np.mean([row[column] for row in group]))

        def std(column):
            return float(np.std([row[column] for row in group], ddof=1)) if len(group) > 1 else 0.0

        summary.append((mean("val_unobserved_macro_f1"), std("val_unobserved_macro_f1"),
                        mean("val_unobserved_recall_hard"), mean("val_unobserved_precision_hard"),
                        key))
    summary.sort(reverse=True)

    print(f"\nValidation patients only, mean over {len(rows) // len(summary)} blocks, best first:")
    print(f"{'hidden':>7}{'dropout':>9}{'lr':>8}{'decay':>8}{'macro-F1':>18}{'hard recall':>13}"
          f"{'hard prec.':>12}")
    for f1, f1_std, recall, precision, (hidden, dropout, lr, decay) in summary:
        print(f"{hidden:>7}{dropout:>9}{lr:>8}{decay:>8}{f1:>11.3f} +/- {f1_std:.3f}"
              f"{recall:>13.3f}{precision:>12.3f}")
    return summary


def main(cli_args=None):
    args = parse_args(cli_args)
    from adapter import load_frozen

    device = resolve_device(args.device)
    graph = load_frozen("Calvin", "conv-50")
    grid = settings_grid()
    date, commit = datetime.now().isoformat(timespec="seconds"), code_version()

    rows = []
    for index in range(args.blocks):
        first_seed = args.first_simulator_seed + index * args.block_step
        datasets = make_splits(graph, n_runs=args.runs, first_seed=first_seed, leak=args.leak)
        print(f"Block {first_seed}: {len(grid)} settings ...", flush=True)
        for settings in grid:
            scores = validate_setting(datasets, settings, args, device)
            rows.append({
                "date": date, "commit": commit, "model": args.model, "leak": args.leak,
                "first_seed": first_seed, **settings, **scores,
            })
    append_rows(args.results, rows, columns=RESULT_COLUMNS)
    print_ranking(rows)
    print("\nAppended", len(rows), "rows to:", args.results)
    return rows


if __name__ == "__main__":
    main()
