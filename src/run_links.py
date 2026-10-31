"""Train and evaluate the task 2 link scorer on simulated damage to Calvin's memory graph.

For every healthy link the model scores the chance that it still works. For every truly hard
memory, its top-scored link is the cue to try (hit@1). The cue is also ranked a second way: link
score times a task 1 model's predicted chance that the memory at the other end is accessible
("with task 1"). That task 1 model is a GraphSAGE memory classifier trained on the same patients
with the same settings as ``run_gcn.py --model sage``; neither model is changed by this.
Finally the two are scored together, end to end, as a carer would use them: task 1 says which
memories are hard, and task 2 suggests the cue for each of them. As for task 1, the experiment is repeated
over several seed blocks of patients, reported as mean +/- standard deviation over the blocks,
and one row per block is appended to ``results/task_b.csv``.

Example:
    python src/run_links.py                    # leak 0.3, 5 blocks
    python src/run_links.py --leak 0.6
    python src/run_links.py --random-damage
"""

import argparse
import json
from datetime import datetime
from pathlib import Path

import torch
from torch_geometric.loader import DataLoader

from gcn_model import MemorySAGE
from gcn_train import TrainingConfig, fit, set_random_seed
from link_data import NUM_LINK_FEATURES, make_link_splits
from link_model import LinkScorer
from link_train import (
    CUE_SUBSETS,
    LINK_SUBSETS,
    evaluate_links,
    fit_links,
    link_pos_weight,
)
from gcn_data import NUM_NODE_FEATURES
from run_gcn import append_rows, code_version, graph_seeds, resolve_device, summarise_scores
from simulator import SEVERITY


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
    "val_unobserved_roc_auc",
    *(
        f"{subset}_{metric}"
        for subset in LINK_SUBSETS
        for metric in ("roc_auc", "average_precision", "share_working")
    ),
    *(f"unobserved_roc_auc_{severity}" for severity in SEVERITY),
    *(
        f"{subset}_{metric}"
        for subset in CUE_SUBSETS
        for metric in ("hit_at_1", "share_with_valid_cue", "hard")
    ),
    *(f"{subset}_hit_at_1_with_task1" for subset in CUE_SUBSETS),
    *(
        f"{subset}_end_to_end_{metric}"
        for subset in CUE_SUBSETS
        for metric in ("hit_rate", "coverage", "precision")
    ),
    *(f"unobserved_called_hard_truly_{name}" for name in ("accessible", "hard", "lost")),
)


def parse_args(args=None):
    parser = argparse.ArgumentParser(
        description="Train a link scorer on simulated Calvin memory damage."
    )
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
    parser.add_argument("--output-dir", default="outputs/links")
    parser.add_argument(
        "--results",
        default="results/task_b.csv",
        help="CSV that gets one row per block appended",
    )
    return parser.parse_args(args)


def evaluate_test_links(model, graphs, criterion, batch_size, device, node_model=None):
    """Evaluate the untouched test set pooled and per severity."""
    if not graphs:
        raise ValueError("at least one test graph is required")

    def pooled(selection):
        loader = DataLoader(selection, batch_size=batch_size, shuffle=False)
        return evaluate_links(model, loader, criterion, torch.device(device), node_model)

    severities = list(dict.fromkeys(getattr(graph, "severity", None) for graph in graphs))
    return {
        "pooled": pooled(graphs),
        "by_severity": {
            str(severity): pooled(
                [graph for graph in graphs if getattr(graph, "severity", None) == severity]
            )
            for severity in severities
        },
    }


def run_block(graph, args, first_seed, device, output_dir):
    """Run the whole experiment on one seed block and return its result."""
    datasets = make_link_splits(
        graph,
        n_runs=args.runs,
        first_seed=first_seed,
        leak=args.leak,
        shuffle_damage=args.random_damage,
    )

    # Seed before the model is built, so its starting weights are the same every time.
    set_random_seed(args.model_seed)
    model = LinkScorer(
        input_dim=NUM_NODE_FEATURES,
        link_dim=NUM_LINK_FEATURES,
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
    training = fit_links(
        model,
        datasets["train"],
        datasets["val"],
        output_dir / "best_model.pt",
        config=config,
        device=device,
    )

    # The task 1 model for ranking cues: trained on the same train and validation patients, with
    # the same settings and seed as run_gcn.py --model sage, so it is the same model.
    set_random_seed(args.model_seed)
    node_model = MemorySAGE(
        input_dim=NUM_NODE_FEATURES, hidden_dim=args.hidden_dim, dropout=args.dropout
    )
    node_training = fit(
        node_model,
        datasets["train"],
        datasets["val"],
        output_dir / "task1_model.pt",
        config=config,
        device=device,
    )

    # Test labels are first used here, after training and checkpoint selection.
    criterion = torch.nn.BCEWithLogitsLoss(
        pos_weight=link_pos_weight(datasets["train"]).to(device)
    )
    testing = evaluate_test_links(
        model,
        datasets["test"],
        criterion,
        batch_size=args.batch_size,
        device=device,
        node_model=node_model,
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
        "task1_training": {
            key: node_training[key]
            for key in ("best_epoch", "best_validation_score", "epochs_ran")
        },
        "test": testing,
    }


def result_row(args, block, date, commit):
    """Flatten one block's result into a row of RESULT_COLUMNS."""
    pooled = block["test"]["pooled"]
    row = {
        "date": date,
        "commit": commit,
        "model": "sage_links",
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
        "val_unobserved_roc_auc": block["training"]["best_validation_score"],
    }
    for subset in LINK_SUBSETS:
        for metric in ("roc_auc", "average_precision", "share_working"):
            row[f"{subset}_{metric}"] = pooled["metrics"][subset][metric]
    for severity in SEVERITY:
        result = block["test"]["by_severity"].get(severity)
        row[f"unobserved_roc_auc_{severity}"] = (
            result["metrics"]["unobserved"]["roc_auc"] if result else None
        )
    for subset in CUE_SUBSETS:
        for metric in ("hit_at_1", "share_with_valid_cue", "hard"):
            row[f"{subset}_{metric}"] = pooled["cues"][subset][metric]
    with_task1 = pooled.get("cues_with_task1")
    for subset in CUE_SUBSETS:
        row[f"{subset}_hit_at_1_with_task1"] = (
            with_task1[subset]["hit_at_1"] if with_task1 else None
        )
    end_to_end = pooled.get("end_to_end")
    for subset in CUE_SUBSETS:
        for metric in ("hit_rate", "coverage", "precision"):
            row[f"{subset}_end_to_end_{metric}"] = (
                end_to_end[subset][metric] if end_to_end else None
            )
    for name in ("accessible", "hard", "lost"):
        row[f"unobserved_called_hard_truly_{name}"] = (
            end_to_end["unobserved"][f"share_called_hard_truly_{name}"] if end_to_end else None
        )
    return row


def print_report(rows):
    """Print each block, then mean +/- std over blocks."""
    def mean_std(column):
        values = [row[column] for row in rows if row[column] is not None]
        if not values:
            return "n/a"
        summary = summarise_scores(values)
        return f"{summary['mean']:.3f} +/- {summary['std']:.3f}"

    print()
    for row in rows:
        print(
            f"Block {row['first_seed']:>6}: best epoch {row['best_epoch']:>3}, "
            f"test ROC-AUC unobserved links {row['unobserved_roc_auc']:.3f}, "
            f"hit@1 {row['all_hit_at_1']:.3f}"
        )

    print(f"\nTest patients, mean +/- std over {len(rows)} blocks:")
    print(f"{'':<20}" + "".join(f"{subset + ' links':>20}" for subset in LINK_SUBSETS))
    for label, metric in (
        ("ROC-AUC", "roc_auc"),
        ("average precision", "average_precision"),
        ("share working", "share_working"),
    ):
        print(
            f"{label:<20}"
            + "".join(f"{mean_std(f'{subset}_{metric}'):>20}" for subset in LINK_SUBSETS)
        )
    print(
        "Unobserved-link ROC-AUC by severity: "
        + ", ".join(
            f"{severity} {mean_std(f'unobserved_roc_auc_{severity}')}" for severity in SEVERITY
        )
    )
    print("\nCue ranking on truly hard memories (top-scored link is a working cue):")
    for subset in CUE_SUBSETS:
        print(
            f"  {subset + ' hard memories':<26} hit@1 {mean_std(f'{subset}_hit_at_1')}, "
            f"share with a valid cue {mean_std(f'{subset}_share_with_valid_cue')}, "
            f"memories per block {mean_std(f'{subset}_hard')}"
        )
    print("Cue ranking by link score x task 1's P(other end accessible):")
    for subset in CUE_SUBSETS:
        print(
            f"  {subset + ' hard memories':<26} hit@1 "
            f"{mean_std(f'{subset}_hit_at_1_with_task1')}"
        )
    print("\nEnd to end (task 1 picks the hard memories, task 2 their cue):")
    for subset in CUE_SUBSETS:
        print(
            f"  {subset + ' memories':<26} hit rate {mean_std(f'{subset}_end_to_end_hit_rate')}, "
            f"coverage {mean_std(f'{subset}_end_to_end_coverage')}, "
            f"precision {mean_std(f'{subset}_end_to_end_precision')}"
        )
    print(
        "  unobserved memories called hard are truly: "
        + ", ".join(
            f"{name} {mean_std(f'unobserved_called_hard_truly_{name}')}"
            for name in ("accessible", "hard", "lost")
        )
    )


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
    experiment_dir = Path(args.output_dir) / f"{damage}_leak{args.leak}"

    print("Loading Calvin's frozen healthy graph ...")
    graph = load_frozen("Calvin", "conv-50")

    first_seeds = [
        args.first_simulator_seed + index * args.block_step for index in range(args.blocks)
    ]
    blocks = []
    for first_seed in first_seeds:
        print(
            f"Block {first_seed}: {args.runs} patients x 3 severities, leak {args.leak}, "
            f"{damage} damage, training the link scorer on {device} ..."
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
    append_rows(args.results, rows, columns=RESULT_COLUMNS)
    print_report(rows)
    print("\nSaved checkpoints and metrics in:", experiment_dir)
    print("Appended", len(rows), "rows to:", args.results)
    return {"blocks": blocks, "rows": rows}


if __name__ == "__main__":
    main()
