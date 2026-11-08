"""Chooses how picky GNNExplainer is (its cost per kept link, edge_size) on validation patients.

The choice uses only the model, never the answer key of src/explain_truth.py, so the comparison
with the answer key in step 3 stays fair. For every setting in EDGE_SIZES, GNNExplainer explains
1 unasked memory per label in each validation patient (30 patients, so 90 memories) with 2 seeds.
The score is necessity: take the top k links of the explanation off the map and count how often
the model changes its label (k = 1, 2, 3, averaged). A good explanation finds the links the model
needs. One row per setting goes to results/tuning_explainer.csv, and the best setting goes into
EDGE_SIZE in src/explain_model.py by hand.

Example:
python src/tune_explainer.py
"""
import argparse
from datetime import datetime

import numpy as np

from adapter import load_frozen
from explain_model import (EDGE_SIZES, EXPLAINER_EPOCHS, average_explanations, load_or_train,
                           necessity, ranked, reach, stability)
from gcn_data import make_splits
from run_explain import experiment_dir, explain_patients
from run_gcn import append_rows, code_version

# Where the tuning rows go, next to the other tuning files
RESULTS = "results/tuning_explainer.csv"
COLUMNS = ("date", "commit", "leak", "first_seed", "edge_size", "memories", "necessity_1",
           "necessity_2", "necessity_3", "necessity_mean", "random_necessity_mean", "stability")

# How many of the top links are taken off
TOP_K = (1, 2, 3)


def parse_args(args=None):
    parser = argparse.ArgumentParser(description="Choose GNNExplainer's edge_size.")
    parser.add_argument("--leak", type=float, default=0.3)
    parser.add_argument("--first-seed", type=int, default=0)
    parser.add_argument("--runs", type=int, default=50)
    parser.add_argument("--explainer-seeds", type=int, default=2)
    parser.add_argument("--output-dir", default="outputs/explain")
    return parser.parse_args(args)


def necessity_scores(model, patients, memories, seed=0):
    """The share of memories whose label changes when the top k links are taken off, for every k,
    ranked by the explanation and at random, as ({k: share}, {k: share})."""
    by_patient = {(int(data.seed), data.severity): data for data in patients}
    rng = np.random.default_rng(seed)
    explained, random = {k: [] for k in TOP_K}, {k: [] for k in TOP_K}

    # Take off the explanation's top links, and as many random links the model can see
    for (patient, severity, row), memory in memories.items():
        data = by_patient[patient, severity]
        visible = sum(reach(data, row), [])
        order = ranked(memory["link_scores"], visible, rng)
        shuffled = list(rng.permutation(visible))
        for k in TOP_K:
            explained[k].append(necessity(model, data, row, order, k))
            random[k].append(necessity(model, data, row, shuffled, k))

    return ({k: float(np.mean(values)) for k, values in explained.items()},
            {k: float(np.mean(values)) for k, values in random.items()})


def main(cli_args=None):
    args = parse_args(cli_args)
    graph = load_frozen("Calvin", "conv-50")
    splits = make_splits(graph, n_runs=args.runs, first_seed=args.first_seed, leak=args.leak)
    output_dir = experiment_dir(args.output_dir, args.leak, args.first_seed)
    output_dir.mkdir(parents=True, exist_ok=True)
    model = load_or_train(splits, output_dir / "best_model.pt")
    date, commit = datetime.now().isoformat(timespec="seconds"), code_version()
    rows = []

    # Explain the same validation memories with every setting and score how much the model needs
    # the links it picks
    for edge_size in EDGE_SIZES:
        settings = argparse.Namespace(per_class=1, explainer_seeds=args.explainer_seeds,
                                      epochs=EXPLAINER_EPOCHS, edge_size=edge_size)
        records = explain_patients(model, splits["val"], settings)
        memories = average_explanations(records)
        explained, random = necessity_scores(model, splits["val"], memories)
        rows.append({"date": date, "commit": commit, "leak": args.leak,
                     "first_seed": args.first_seed, "edge_size": edge_size,
                     "memories": len(memories),
                     **{f"necessity_{k}": explained[k] for k in TOP_K},
                     "necessity_mean": float(np.mean(list(explained.values()))),
                     "random_necessity_mean": float(np.mean(list(random.values()))),
                     "stability": stability(records)})
        print(f"edge_size {edge_size:<6} necessity (top 1 / 2 / 3 taken off) "
              + " / ".join(f"{explained[k]:.2f}" for k in TOP_K)
              + f", random {rows[-1]['random_necessity_mean']:.2f}, "
              f"stability {rows[-1]['stability']:.0%}", flush=True)

    append_rows(RESULTS, rows, COLUMNS)
    best = max(rows, key=lambda row: row["necessity_mean"])
    print(f"\nbest edge_size: {best['edge_size']} (necessity {best['necessity_mean']:.3f}), "
          f"appended to {RESULTS}")


if __name__ == "__main__":
    main()
