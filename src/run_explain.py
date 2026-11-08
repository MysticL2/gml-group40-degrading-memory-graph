"""Explainability step 2: GNNExplainer on the task 1 GraphSAGE for the test patients of one seed
block, with every explanation saved for step 3.

- Trains GraphSAGE like run_gcn.py --model sage with the tuned settings, on the same patients
  and with the same seed, so it is the same model.
- Picks up to --per-class unasked memories of each label that the model gets right, in every test
  patient (10 patients x 3 severities).
- Explains each with --explainer-seeds seeds, since GNNExplainer starts from random scores.
- Saves outputs/explain/sage_leak<leak>/block<seed>/explanations.pt (not committed) and prints a
  short summary: how many memories, how stable the explanations are, and the mean score of every
  group of inputs.

Example:
python src/run_explain.py
python src/run_explain.py --leak 0.6
"""
import argparse
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

from adapter import load_frozen
from explain_model import (EDGE_SIZE, EXPLAINER_EPOCHS, FEATURE_GROUPS, SAGE_SETTINGS,
                           explain_memory, group_scores, link_scores, links, load_or_train,
                           make_explainer, pick_memories, stability)
from gcn_data import TARGET_LABELS, make_splits
from run_gcn import code_version
from simulator import SEVERITY


def parse_args(args=None):
    parser = argparse.ArgumentParser(description="GNNExplainer on the task 1 GraphSAGE.")
    parser.add_argument("--leak", type=float, default=0.3)
    parser.add_argument("--first-seed", type=int, default=0, help="the seed block")
    parser.add_argument("--runs", type=int, default=50, help="patients in the block")
    parser.add_argument("--per-class", type=int, default=3,
                        help="memories explained per label and test patient")
    parser.add_argument("--explainer-seeds", type=int, default=3)
    parser.add_argument("--epochs", type=int, default=EXPLAINER_EPOCHS,
                        help="GNNExplainer's training rounds per memory")
    parser.add_argument("--edge-size", type=float, default=EDGE_SIZE,
                        help="GNNExplainer's cost per link it keeps, larger keeps fewer")
    parser.add_argument("--split", choices=("val", "test"), default="test",
                        help="whose memories to explain, val only for tune_explainer.py")
    parser.add_argument("--output-dir", default="outputs/explain")
    return parser.parse_args(args)


def experiment_dir(output_dir, leak, first_seed):
    """Where the model and the explanations of one leak and seed block go."""
    return Path(output_dir) / f"sage_leak{leak}" / f"block{first_seed}"


def explanations_path(output_dir, leak, first_seed, split, edge_size):
    """The file of the explanations of one leak, seed block, split and edge_size."""
    return experiment_dir(output_dir, leak, first_seed) / f"explanations_{split}_edge{edge_size}.pt"


def explain_patients(model, patients, args):
    """Every explanation of the picked memories of the patients, as a list of records. A record is
    explain_memory's output plus which patient, memory and explainer seed it is."""
    explainer = make_explainer(model, epochs=args.epochs, edge_size=args.edge_size)
    records = []

    # Pick the memories of every patient, the same ones every time for the same patient
    for data in patients:
        seed = int(data.seed)
        rng = np.random.default_rng([seed, list(SEVERITY).index(data.severity)])
        with torch.no_grad():
            probabilities = model(data.x, data.edge_index).softmax(dim=1)

        # Explain every picked memory once per explainer seed
        for row in pick_memories(model, data, args.per_class, rng):
            for explainer_seed in range(args.explainer_seeds):
                record = explain_memory(explainer, data, row, explainer_seed)
                record.update(seed=seed, severity=data.severity, row=row,
                              node=int(data.node_id[row]), label=int(data.y[row]),
                              confidence=float(probabilities[row].max()),
                              asked=data.revealed.clone(), explainer_seed=explainer_seed)
                records.append(record)

    return records


def asked_neighbour_scores(records, link_list, node_ids):
    """The mean score of a memory's own links to asked and to unasked neighbours, over all
    explanations, as (asked, unasked)."""
    row_of = {node: row for row, node in enumerate(node_ids)}
    scores = {True: [], False: []}

    # Sort the scores of every memory's own links by whether the other end was asked
    for record in records:
        link_score = link_scores(record["edge_mask"])
        for index, link in enumerate(link_list):
            if record["node"] in link:
                other = link[0] if link[1] == record["node"] else link[1]
                scores[bool(record["asked"][row_of[other]])].append(float(link_score[index]))

    return np.mean(scores[True]), np.mean(scores[False])


def print_summary(records, link_list, node_ids):
    """How many memories were explained, how stable the explanations are, the mean score of every
    group of inputs per label, and the scores of links to asked and unasked neighbours."""
    memories = {(record["seed"], record["severity"], record["row"]): record["label"]
                for record in records}
    print(f"\n{len(memories)} memories explained, {len(records)} explanations")
    for label_id, label in enumerate(TARGET_LABELS):
        print(f"  {label:<11}{sum(value == label_id for value in memories.values())}")
    print(f"top-3 links shared between explainer seeds: {stability(records):.0%}")

    # The mean score of every group, over the memory's own inputs that are not 0, per label
    print("\nmean score of the memory's own inputs (0 to 1, only inputs that are not 0), per label")
    print(f"  {'':<14}" + "".join(f"{label:>12}" for label in TARGET_LABELS))
    for group in FEATURE_GROUPS:
        cells = []
        for label_id in range(len(TARGET_LABELS)):
            values = [group_scores(record["own_feature_scores"], record["own_present"])[group]
                      for record in records if record["label"] == label_id]
            values = [value for value in values if value is not None]
            cells.append(f"{np.mean(values):>8.3f} ({len(values):>3})" if values else f"{'-':>12}")
        print(f"  {group:<14}" + "".join(cells))
    print("  (in brackets: explanations where the memory has that input)")

    asked, unasked = asked_neighbour_scores(records, link_list, node_ids)
    print(f"\nmean score of a memory's own links: to an asked neighbour {asked:.3f}, "
          f"to an unasked one {unasked:.3f}")


def main(cli_args=None):
    args = parse_args(cli_args)
    graph = load_frozen("Calvin", "conv-50")
    output_dir = experiment_dir(args.output_dir, args.leak, args.first_seed)
    output_dir.mkdir(parents=True, exist_ok=True)

    # The same patients and model as run_gcn.py --model sage
    splits = make_splits(graph, n_runs=args.runs, first_seed=args.first_seed, leak=args.leak)
    model = load_or_train(splits, output_dir / "best_model.pt")

    started = time.time()
    records = explain_patients(model, splits[args.split], args)
    print(f"explained in {time.time() - started:.0f} s")

    path = explanations_path(args.output_dir, args.leak, args.first_seed, args.split,
                             args.edge_size)
    link_list, node_ids = links(splits["test"][0]), splits["test"][0].node_id.tolist()
    torch.save({"date": datetime.now().isoformat(timespec="seconds"), "commit": code_version(),
                "settings": {**vars(args), **SAGE_SETTINGS},
                "links": link_list, "node_ids": node_ids, "records": records}, path)
    print_summary(records, link_list, node_ids)
    print(f"\nsaved {path}")


if __name__ == "__main__":
    main()
