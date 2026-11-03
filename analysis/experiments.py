"""Tunes and tests the baselines of src/baselines_task1.py and src/baselines_task2.py on the same
patients, splits and scores as src/run_gcn.py and src/run_links.py.

Experiments:
- tune scores every setting in GRIDS on the validation patients of each seed block at leak 0.3,
  appends one row per (baseline, setting, block) to results/tuning_baselines_task1.csv and prints
  the best setting per baseline, which then goes into SETTINGS by hand.
- test scores every baseline with its SETTINGS on the test patients of each seed block and appends
  one row per (baseline, block) to results/task_a.csv, with the same columns as run_gcn.py.
- --links does the same for the task 2 baselines, tuned on ROC-AUC of the unobserved links and
  written to results/tuning_baselines_task2.csv and results/task_b.csv like run_links.py.

Run from the main folder, for example:
python analysis/experiments.py tune
python analysis/experiments.py test
python analysis/experiments.py test --leak 0.6
python analysis/experiments.py test --random-damage
python analysis/experiments.py test --links
"""
import argparse
import itertools
import json
import os
import sys
from datetime import datetime

# Let Python find the modules in src/, since this script lives in analysis/
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import numpy as np
import torch

import baselines_task1
import baselines_task2
from adapter import load_frozen
from baselines_task1 import stack
from gcn_data import make_splits
from gcn_metrics import CLASS_NAMES, evaluate_predictions, primary_score
from link_data import make_link_splits
from link_train import CUE_SUBSETS, LINK_SUBSETS, cue_hits, link_metrics, summarise_cues
from run_gcn import RESULT_COLUMNS, SUBSET_COLUMN, SUBSETS, append_rows, code_version
from run_links import RESULT_COLUMNS as LINK_RESULT_COLUMNS
from simulator import SEVERITY

# The five seed blocks of run_gcn.py and run_links.py, 50 patients each
BLOCKS = (0, 1000, 2000, 3000, 4000)
RUNS = 50

# Where the tuning rows go, one file per task
TUNING_RESULTS = "results/tuning_baselines_task1.csv"
LINK_TUNING_RESULTS = "results/tuning_baselines_task2.csv"

# The columns of a task 1 tuning row, scored with macro F1 on the unobserved memories
TUNING_COLUMNS = ("date", "commit", "model", "leak", "first_seed", "settings",
                  "val_unobserved_macro_f1")

# The columns of a task 2 tuning row, scored with ROC-AUC on the unobserved links
LINK_TUNING_COLUMNS = ("date", "commit", "model", "leak", "first_seed", "settings",
                       "val_unobserved_roc_auc")


def parse_args():
    parser = argparse.ArgumentParser(description="Tune or test the baselines.")
    parser.add_argument("experiment", choices=("tune", "test"))
    parser.add_argument("--leak", type=float, default=0.3)
    parser.add_argument("--random-damage", action="store_true")
    parser.add_argument("--links", action="store_true", help="the task 2 baselines")
    return parser.parse_args()


def by_severity_of(graphs):
    """The patients per severity, as {severity: patients}."""
    return {severity: [graph for graph in graphs if graph.severity == severity]
            for severity in SEVERITY}


def score(predict, graphs):
    """The scores of one task 1 baseline over a list of patients, pooled like run_gcn.py. Returns
    the report of gcn_metrics.evaluate_predictions, with "all", "revealed" and "unrevealed"."""
    predicted = np.concatenate([predict(graph) for graph in graphs])

    return evaluate_predictions(torch.tensor(stack(graphs, "y")), torch.tensor(predicted),
                                torch.tensor(stack(graphs, "revealed")))


def score_links(score_links_of, graphs):
    """The scores of one task 2 baseline over a list of patients, pooled like run_links.py. Returns
    "metrics" from link_train.link_metrics and "cues" from link_train.summarise_cues."""
    scores = [score_links_of(graph) for graph in graphs]
    counts = {subset: {"hard": 0, "with_valid_cue": 0, "hits": 0} for subset in CUE_SUBSETS}

    # Count the hard to reach memories and how often their top link is a valid cue, per patient
    for graph, link_scores in zip(graphs, scores):
        hits = cue_hits(link_scores, graph.link_index, graph.link_y, graph.y, graph.hops,
                        graph.story_index, graph.revealed)
        for subset, values in hits.items():
            for key, value in values.items():
                counts[subset][key] += value

    metrics = link_metrics(np.concatenate(scores), torch.cat([graph.link_y for graph in graphs]),
                           torch.cat([graph.link_observed for graph in graphs]))

    return {"metrics": metrics, "cues": summarise_cues(counts)}


def unobserved_auc(score_links_of, graphs):
    """ROC-AUC of one task 2 baseline on the links where neither end was asked."""
    return score_links(score_links_of, graphs)["metrics"]["unobserved"]["roc_auc"]


def print_best(scores, path):
    """Prints the mean and std over the blocks of every setting, and the best setting per
    baseline."""
    # Go through the baselines, then their settings
    for name, by_setting in scores.items():
        print(f"\n{name}")
        for settings, values in by_setting.items():
            print(f"  {settings:<75}{np.mean(values):.3f} ± {np.std(values, ddof=1):.3f}")
        best = max(by_setting, key=lambda settings: np.mean(by_setting[settings]))
        print(f"  best: {best} ({np.mean(by_setting[best]):.3f})")

    print(f"\nappended to {path}")


def tune(graph, args):
    """Scores every setting of every tuned task 1 baseline on the validation patients of each block,
    and prints the mean over the blocks per setting and the best one per baseline."""
    date, commit = datetime.now().isoformat(timespec="seconds"), code_version()
    scores = {name: {} for name in baselines_task1.GRIDS}

    # Simulate the patients of every block once and score every setting on them
    for first_seed in BLOCKS:
        print(f"block {first_seed}", flush=True)
        splits = make_splits(graph, n_runs=RUNS, first_seed=first_seed, leak=args.leak)
        rows = []

        # Fit every setting on the training patients and score it on the validation patients
        for name, grid in baselines_task1.GRIDS.items():
            for values in itertools.product(*grid.values()):
                settings = dict(zip(grid, values))
                predict = baselines_task1.BASELINES[name](splits["train"], splits["val"],
                                                          **settings)
                f1 = primary_score(score(predict, splits["val"]))
                scores[name].setdefault(json.dumps(settings), []).append(f1)
                rows.append({"date": date, "commit": commit, "model": name, "leak": args.leak,
                             "first_seed": first_seed, "settings": json.dumps(settings),
                             "val_unobserved_macro_f1": f1})

        append_rows(TUNING_RESULTS, rows, TUNING_COLUMNS)

    print_best(scores, TUNING_RESULTS)


def tune_links(graph, args):
    """Like tune, for the task 2 baselines, on validation ROC-AUC of the unobserved links."""
    date, commit = datetime.now().isoformat(timespec="seconds"), code_version()
    scores = {name: {} for name in baselines_task2.GRIDS}

    # Simulate the patients of every block once and score every setting on them
    for first_seed in BLOCKS:
        print(f"block {first_seed}", flush=True)
        splits = make_link_splits(graph, n_runs=RUNS, first_seed=first_seed, leak=args.leak)
        rows = []

        # Fit every setting on the training patients and score it on the validation patients
        for name, grid in baselines_task2.GRIDS.items():
            for values in itertools.product(*grid.values()):
                settings = dict(zip(grid, values))
                score_links_of = baselines_task2.BASELINES[name](splits["train"], splits["val"],
                                                                 **settings)
                auc = unobserved_auc(score_links_of, splits["val"])
                scores[name].setdefault(json.dumps(settings), []).append(auc)
                rows.append({"date": date, "commit": commit, "model": name, "leak": args.leak,
                             "first_seed": first_seed, "settings": json.dumps(settings),
                             "val_unobserved_roc_auc": auc})

        append_rows(LINK_TUNING_RESULTS, rows, LINK_TUNING_COLUMNS)

    print_best(scores, LINK_TUNING_RESULTS)


def shared_columns(name, first_seed, args, date, commit):
    """The columns every result row has, which say what was run."""
    return {"date": date, "commit": commit, "model": name, "person": "Calvin",
            "damage": "random" if args.random_damage else "age", "leak": args.leak, "runs": RUNS,
            "first_seed": first_seed, "model_seed": 0}


def result_row(name, first_seed, val_f1, test_report, by_severity, args, date, commit):
    """One row of run_gcn.RESULT_COLUMNS. The network columns are only filled for sage no links."""
    settings = baselines_task1.SETTINGS.get(name, {})
    row = {**shared_columns(name, first_seed, args, date, commit),
           "hidden_dim": settings.get("hidden_dim"), "dropout": settings.get("dropout"),
           "learning_rate": settings.get("learning_rate"), "best_epoch": None,
           "val_unobserved_macro_f1": val_f1}

    # Fill the scores for all, observed and unobserved memories
    for subset in SUBSETS:
        report = test_report[subset]
        prefix = SUBSET_COLUMN[subset]
        row[f"{prefix}_macro_f1"] = report["macro_f1"]
        row[f"{prefix}_balanced_accuracy"] = report["balanced_accuracy"]
        row[f"{prefix}_accuracy"] = report["accuracy"]

        # Fill the recall of every label
        for label in CLASS_NAMES:
            row[f"{prefix}_recall_{label}"] = report["per_class"][label]["recall"]

    # Fill the macro F1 on the unobserved memories per severity
    for severity in SEVERITY:
        row[f"unobserved_macro_f1_{severity}"] = by_severity[severity]

    return row


def link_result_row(name, first_seed, val_auc, report, by_severity, args, date, commit):
    """One row of run_links.RESULT_COLUMNS. The network and task 1 columns stay empty."""
    row = {**shared_columns(name, first_seed, args, date, commit),
           "val_unobserved_roc_auc": val_auc}

    # Fill ROC-AUC, average precision and the share of working links for every subset of links
    for subset in LINK_SUBSETS:
        for metric in ("roc_auc", "average_precision", "share_working"):
            row[f"{subset}_{metric}"] = report["metrics"][subset][metric]

    # Fill ROC-AUC on the unobserved links per severity
    for severity in SEVERITY:
        row[f"unobserved_roc_auc_{severity}"] = by_severity[severity]

    # Fill hit@1 and how many hard to reach memories have a valid cue, for all and unobserved ones
    for subset in CUE_SUBSETS:
        for metric in ("hit_at_1", "share_with_valid_cue", "hard"):
            row[f"{subset}_{metric}"] = report["cues"][subset][metric]

    return row


def print_summary(rows, names, columns, title):
    """Prints the mean ± std over the blocks of some columns, one line per baseline."""
    print(f"\n{title}, test patients, mean ± std over {len(BLOCKS)} blocks")
    print(f"  {'baseline':<32}" + "".join(f"{column:>32}" for column in columns))

    # Average every column over the blocks of one baseline
    for name in names:
        mine = [row for row in rows if row["model"] == name]
        cells = []
        for column in columns:
            values = [row[column] for row in mine]
            cells.append(f"{np.mean(values):.3f} ± {np.std(values, ddof=1):.3f}")
        print(f"  {name:<32}" + "".join(f"{cell:>32}" for cell in cells))


def test(graph, args):
    """Scores every task 1 baseline with its SETTINGS on the test patients of each block, appends
    the rows to results/task_a.csv and prints the mean over the blocks."""
    date, commit = datetime.now().isoformat(timespec="seconds"), code_version()
    rows = []

    # Simulate the patients of every block once and test every baseline on them
    for first_seed in BLOCKS:
        print(f"block {first_seed}", flush=True)
        splits = make_splits(graph, n_runs=RUNS, first_seed=first_seed, leak=args.leak,
                             shuffle_damage=args.random_damage)

        # Fit every baseline, then score it on the validation and test patients
        for name, fit in baselines_task1.BASELINES.items():
            predict = fit(splits["train"], splits["val"], **baselines_task1.SETTINGS.get(name, {}))
            val_f1 = primary_score(score(predict, splits["val"]))
            test_report = score(predict, splits["test"])
            by_severity = {severity: primary_score(score(predict, patients))
                           for severity, patients in by_severity_of(splits["test"]).items()}
            rows.append(result_row(name, first_seed, val_f1, test_report, by_severity, args,
                                   date, commit))

    append_rows("results/task_a.csv", rows, RESULT_COLUMNS)
    damage = "random damage" if args.random_damage else f"leak {args.leak}"
    print_summary(rows, baselines_task1.BASELINES,
                  ("unobserved_macro_f1", "unobserved_recall_hard", "observed_macro_f1"), damage)
    print("\nappended", len(rows), "rows to results/task_a.csv")


def test_links(graph, args):
    """Like test, for the task 2 baselines, appended to results/task_b.csv."""
    date, commit = datetime.now().isoformat(timespec="seconds"), code_version()
    rows = []

    # Simulate the patients of every block once and test every baseline on them
    for first_seed in BLOCKS:
        print(f"block {first_seed}", flush=True)
        splits = make_link_splits(graph, n_runs=RUNS, first_seed=first_seed, leak=args.leak,
                                  shuffle_damage=args.random_damage)

        # Fit every baseline, then score it on the validation and test patients
        for name, fit in baselines_task2.BASELINES.items():
            score_links_of = fit(splits["train"], splits["val"],
                                 **baselines_task2.SETTINGS.get(name, {}))
            val_auc = unobserved_auc(score_links_of, splits["val"])
            report = score_links(score_links_of, splits["test"])
            by_severity = {severity: unobserved_auc(score_links_of, patients)
                           for severity, patients in by_severity_of(splits["test"]).items()}
            rows.append(link_result_row(name, first_seed, val_auc, report, by_severity, args,
                                        date, commit))

    append_rows("results/task_b.csv", rows, LINK_RESULT_COLUMNS)
    damage = "random damage" if args.random_damage else f"leak {args.leak}"
    print_summary(rows, baselines_task2.BASELINES,
                  ("unobserved_roc_auc", "all_hit_at_1", "unobserved_hit_at_1"), damage)
    print("\nappended", len(rows), "rows to results/task_b.csv")


if __name__ == "__main__":
    args = parse_args()
    graph = load_frozen("Calvin", "conv-50")

    # Pick the experiment from the command and whether --links is given
    experiments = {("tune", False): tune, ("test", False): test,
                   ("tune", True): tune_links, ("test", True): test_links}
    experiments[args.experiment, args.links](graph, args)
