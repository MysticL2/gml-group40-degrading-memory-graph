"""Tune the task 2 link scorer on the validation patients only, like tune_gcn.py does for task 1.

Every setting of tune_gcn.GRID is trained on the training patients of each seed block and scored
on that block's validation patients (ROC-AUC on unobserved links, the score training already stops
on). The chosen setting is tested once afterwards with run_links.py. One row per (setting, block)
is appended to results/tuning_task2.csv.

Example:
python src/tune_links.py
"""
import argparse
import tempfile
from datetime import datetime
from pathlib import Path

import numpy as np

from adapter import load_frozen
from gcn_data import NUM_NODE_FEATURES
from gcn_train import TrainingConfig, set_random_seed
from link_data import NUM_LINK_FEATURES, make_link_splits
from link_model import LinkScorer
from link_train import fit_links
from run_gcn import append_rows, code_version
from tune_gcn import GRID, settings_grid

# Where the tuning rows go, next to results/tuning_task1.csv of tune_gcn.py
RESULTS = "results/tuning_task2.csv"

# Columns of the results file, one row per setting and seed block
RESULT_COLUMNS = ("date", "commit", "leak", "first_seed", *GRID, "best_epoch",
                  "val_unobserved_roc_auc")


def parse_args():
    parser = argparse.ArgumentParser(description="Tune the link scorer on validation patients.")
    parser.add_argument("--runs", type=int, default=50, help="simulator seeds per block")
    parser.add_argument("--blocks", type=int, default=5)
    parser.add_argument("--leak", type=float, default=0.3)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--results", default=RESULTS)
    return parser.parse_args()


def validate_setting(datasets, settings, device):
    """Trains one setting on a block's training patients. Returns its best epoch and its ROC-AUC on
    the unobserved links of the validation patients."""
    set_random_seed(0)

    # Build the link scorer and its optimiser settings from this setting
    model = LinkScorer(input_dim=NUM_NODE_FEATURES, link_dim=NUM_LINK_FEATURES,
                       hidden_dim=settings["hidden_dim"], dropout=settings["dropout"])
    config = TrainingConfig(learning_rate=settings["learning_rate"],
                            weight_decay=settings["weight_decay"])

    # Train with early stopping on validation, keeping the checkpoint only until training ends
    with tempfile.TemporaryDirectory() as folder:
        training = fit_links(model, datasets["train"], datasets["val"], Path(folder) / "model.pt",
                             config=config, device=device)
    return {"best_epoch": training["best_epoch"],
            "val_unobserved_roc_auc": training["best_validation_score"]}


def main():
    args = parse_args()
    graph = load_frozen("Calvin", "conv-50")
    date, commit = datetime.now().isoformat(timespec="seconds"), code_version()

    # Score every setting on every seed block, the same blocks as run_links.py
    rows = []
    for first_seed in range(0, args.blocks * 1000, 1000):
        print(f"block {first_seed}", flush=True)

        # Simulate this block's patients once, then train and score every setting on them
        datasets = make_link_splits(graph, n_runs=args.runs, first_seed=first_seed, leak=args.leak)
        for settings in settings_grid():
            rows.append({"date": date, "commit": commit, "leak": args.leak,
                         "first_seed": first_seed, **settings,
                         **validate_setting(datasets, settings, args.device)})

    append_rows(args.results, rows, columns=RESULT_COLUMNS)

    # Collect the validation ROC-AUC of every setting over the blocks
    by_setting = {}
    for row in rows:
        by_setting.setdefault(tuple(row[name] for name in GRID), []).append(
            row["val_unobserved_roc_auc"])

    print(f"\n{'hidden':>7}{'dropout':>9}{'lr':>8}{'decay':>8}{'ROC-AUC':>18}")

    # Print the settings by their mean ROC-AUC over the blocks, best first
    for setting, aucs in sorted(by_setting.items(), key=lambda item: -np.mean(item[1])):
        hidden, dropout, learning_rate, decay = setting
        print(f"{hidden:>7}{dropout:>9}{learning_rate:>8}{decay:>8}"
              f"{np.mean(aucs):>11.3f} ± {np.std(aucs, ddof=1):.3f}")

    print("\nappended", len(rows), "rows to", args.results)


if __name__ == "__main__":
    main()
