"""Explainability step 3: scores GNNExplainer's explanations (src/run_explain.py) against the
model itself and against the answer key (src/explain_truth.py).

Every explanation is averaged over its explainer seeds first, and every score sits next to simple
ways of picking links: at random, and "own links first" (a memory's own links in random order,
then its neighbours' links), which is the bar to beat since most decisive links are own links.

1. Honest? (necessity) Take the top k links of a ranking off the map and count how often the
   model changes its label. Also: take a memory's decisive links off, does the model notice?
2. Right links? (agreement) For memories with a decisive link the model can see: is the top
   link decisive (hit@1), and do decisive links score above the others (ROC-AUC per memory)?
   Also within the memory's own links only.
3. Which inputs? (permutation) Shuffle one group of inputs between memories and count how often
   the model's label for an unasked memory changes. This doesn't depend on the size of the
   numbers, unlike GNNExplainer's input scores, which are printed next to it.
4. Sanity check (--sanity): explain some memories with an untrained model. If its explanations
   look like the trained model's, they come from the map, not from what the model learned.

Prints the tables and appends one row per number to results/explain.csv.

Example:
python src/score_explanations.py
python src/score_explanations.py --sanity
"""
import argparse
from datetime import datetime

import numpy as np
import torch
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

from adapter import load_frozen
from explain_model import (EDGE_SIZE, FEATURE_GROUPS, SAGE_SETTINGS, average_explanations,
                           explain_memory, link_scores, load_or_train, make_explainer, necessity,
                           ranked, reach)
from explain_truth import decisive_links
from gcn_data import NUM_NODE_FEATURES, TARGET_LABELS, make_splits
from gcn_model import MemorySAGE
from run_explain import experiment_dir, explanations_path
from run_gcn import append_rows, code_version
from simulator import Simulator

RESULTS = "results/explain.csv"
COLUMNS = ("date", "commit", "leak", "first_seed", "edge_size", "part", "measure", "ranking",
           "value", "memories")

# How many of the top links are taken off
TOP_K = (1, 2, 3)

# The input groups that are shuffled between memories, with what the simulator says about them.
# The tries are shuffled between asked memories only, so unasked memories keep having none
PERMUTED_GROUPS = {
    "age": "drives damage (rule 1)",
    "retold": "toughness (rule 2)",
    "mentions": "goes with retold, no own effect",
    "route": "no effect (route toughness is off)",
    "text": "no direct effect",
    "tries": "read out the damage of asked memories",
}
TRY_GROUPS = ("free recall", "cued recall", "no recall")


def parse_args(args=None):
    parser = argparse.ArgumentParser(description="Score GNNExplainer's explanations.")
    parser.add_argument("--leak", type=float, default=0.3)
    parser.add_argument("--first-seed", type=int, default=0)
    parser.add_argument("--runs", type=int, default=50)
    parser.add_argument("--edge-size", type=float, default=EDGE_SIZE)
    parser.add_argument("--repeats", type=int, default=5, help="shuffles per input group")
    parser.add_argument("--sanity", action="store_true",
                        help="also explain 30 memories with an untrained model")
    parser.add_argument("--output-dir", default="outputs/explain")
    return parser.parse_args(args)


def rankings(memory, own, further, rng):
    """The visible links in three orders: by GNNExplainer's score, at random, and own links first
    (each part at random)."""
    visible = own + further
    return {
        "GNNExplainer": ranked(memory["link_scores"], visible, rng),
        "random": list(rng.permutation(visible)),
        "own links first": list(rng.permutation(own)) + list(rng.permutation(further)),
    }


def link_positions(link_list):
    """The position of every link in link_list, as {link: position}."""
    return {link: index for index, link in enumerate(link_list)}


def answer_key(graph, patients, memories, leak, link_list):
    """The decisive links of every explained memory that the model can see, as {key: set of link
    positions}. Runs every test patient again once per link (src/explain_truth.py)."""
    sim = Simulator(graph, leak=leak)
    position = link_positions(link_list)
    by_patient = {(int(data.seed), data.severity): data for data in patients}
    key_of = {}

    # One answer key per patient, kept for the memories that were explained
    for patient, severity in {(key[0], key[1]) for key in memories}:
        decisive = decisive_links(sim, sim.run(severity, patient))
        for key, memory in memories.items():
            if key[:2] == (patient, severity):
                own, further = reach(by_patient[patient, severity], key[2])
                visible = set(own + further)
                key_of[key] = {position[link] for link in decisive.get(memory["node"], {})
                               if position[link] in visible}

    return key_of


def honesty(model, by_patient, memories, key_of, rng):
    """Part 1. The share of memories whose label changes when the top k links of each ranking are
    taken off, and, for memories with decisive links, when those are taken off, next to as many
    random links the model can see and as many random links of the memory's own (own links
    matter more, and most decisive links are own links). Returns (top k shares, {"answer key",
    "random", "random own"}: share, memories with decisive links)."""
    changed = {(name, k): [] for name in ("GNNExplainer", "random", "own links first")
               for k in TOP_K}
    off = {"answer key": [], "random": [], "random own": []}

    for key, memory in memories.items():
        data = by_patient[key[:2]]
        own, further = reach(data, key[2])
        for name, order in rankings(memory, own, further, rng).items():
            for k in TOP_K:
                changed[name, k].append(necessity(model, data, key[2], order, k))

        # Does the model notice when the true cause is taken off?
        if key_of[key]:
            decisive = sorted(key_of[key])
            count = len(decisive)
            off["answer key"].append(necessity(model, data, key[2], decisive, count))
            off["random"].append(necessity(model, data, key[2],
                                           list(rng.permutation(own + further)), count))
            off["random own"].append(necessity(model, data, key[2], list(rng.permutation(own)),
                                               count))

    scores = {key: float(np.mean(values)) for key, values in changed.items()}
    return (scores, {name: float(np.mean(values)) for name, values in off.items()},
            len(off["answer key"]))


def agreement(by_patient, memories, key_of, rng):
    """Part 2. For memories with a decisive link the model can see: hit@1 and ROC-AUC per memory
    for each ranking, hit@1 per label, and hit@1 among the memory's own links only."""
    hits = {name: [] for name in ("GNNExplainer", "random", "own links first")}
    aucs = {name: [] for name in hits}
    hits_by_label = {name: {label: [] for label in range(len(TARGET_LABELS))} for name in hits}
    own_hits = {"GNNExplainer": [], "random": []}

    for key, memory in memories.items():
        decisive = key_of[key]
        if not decisive:
            continue
        own, further = reach(by_patient[key[:2]], key[2])
        visible = own + further
        orders = rankings(memory, own, further, rng)

        # The score each ranking gives a link, for ROC-AUC
        given = {"GNNExplainer": memory["link_scores"][visible].numpy(),
                 "random": rng.random(len(visible)),
                 "own links first": np.array([index in own for index in visible], dtype=float)}
        truth = np.array([index in decisive for index in visible])
        for name, order in orders.items():
            hits[name].append(order[0] in decisive)
            hits_by_label[name][memory["label"]].append(order[0] in decisive)
            if 0 < truth.sum() < len(truth):
                aucs[name].append(roc_auc_score(truth, given[name]))

        # Among own links only, when one of them is decisive and there is a choice
        if len(own) > 1 and decisive & set(own):
            top_own = ranked(memory["link_scores"], own, rng)[0]
            own_hits["GNNExplainer"].append(top_own in decisive)
            own_hits["random"].append(rng.choice(own) in decisive)

    mean = lambda values: float(np.mean(values)) if values else float("nan")
    return ({name: mean(values) for name, values in hits.items()},
            {name: mean(values) for name, values in aucs.items()},
            {name: {label: mean(values) for label, values in by_label.items()}
             for name, by_label in hits_by_label.items()},
            {name: mean(values) for name, values in own_hits.items()},
            len(hits["GNNExplainer"]), len(own_hits["GNNExplainer"]))


def columns_of(group):
    """The input columns of a group of PERMUTED_GROUPS, as a tensor."""
    names = TRY_GROUPS if group == "tries" else (group,)
    return torch.tensor([column for name in names for column in range(*FEATURE_GROUPS[name])])


def permutation_importance(model, patients, repeats, rng):
    """Part 3. For every group of PERMUTED_GROUPS, the share of unasked memories whose label
    changes when the group is shuffled between memories (the tries between asked memories)."""
    changed = {group: [] for group in PERMUTED_GROUPS}

    for data in patients:
        with torch.no_grad():
            before = model(data.x, data.edge_index).argmax(dim=1)
        unasked = ~data.revealed
        for group in PERMUTED_GROUPS:
            columns = columns_of(group)
            among = data.revealed if group == "tries" else torch.ones_like(unasked)
            rows = torch.nonzero(among).flatten()
            for _ in range(repeats):
                x = data.x.clone()
                shuffled = rows[torch.from_numpy(rng.permutation(len(rows)))]
                x[rows.unsqueeze(1), columns] = data.x[shuffled.unsqueeze(1), columns]
                with torch.no_grad():
                    after = model(x, data.edge_index).argmax(dim=1)
                changed[group].append(float((after[unasked] != before[unasked]).float().mean()))

    return {group: float(np.mean(values)) for group, values in changed.items()}


def explainer_group_scores(memories):
    """GNNExplainer's mean score of every group of the memory's own inputs (only inputs that are
    not 0), over all explained memories, as {group: (score, memories with that input)}."""
    scores = {}
    for name in FEATURE_GROUPS:
        values = [memory["group_scores"][name] for memory in memories.values()
                  if memory["group_scores"][name] is not None]
        scores[name] = (float(np.mean(values)) if values else None, len(values))

    return scores


def sanity_check(model, by_patient, memories, edge_size, rng, count=30):
    """Part 4. The rank correlation between the trained and an untrained model's link scores over
    the visible links of the first count memories, and the untrained model's hit@1 there."""
    torch.manual_seed(1)
    untrained = MemorySAGE(input_dim=NUM_NODE_FEATURES, hidden_dim=SAGE_SETTINGS["hidden_dim"],
                           dropout=SAGE_SETTINGS["dropout"]).eval()
    explainer = make_explainer(untrained, edge_size=edge_size)
    correlations = []

    for key in sorted(memories)[:count]:
        data = by_patient[key[:2]]
        visible = sum(reach(data, key[2]), [])
        explanation = explain_memory(explainer, data, key[2], explainer_seed=0)
        scores = link_scores(explanation["edge_mask"])
        correlations.append(spearmanr(memories[key]["link_scores"][visible], scores[visible])[0])

    return float(np.nanmean(correlations))


def main(cli_args=None):
    args = parse_args(cli_args)
    graph = load_frozen("Calvin", "conv-50")
    splits = make_splits(graph, n_runs=args.runs, first_seed=args.first_seed, leak=args.leak)
    model = load_or_train(splits, experiment_dir(args.output_dir, args.leak, args.first_seed)
                          / "best_model.pt")
    saved = torch.load(explanations_path(args.output_dir, args.leak, args.first_seed, "test",
                                         args.edge_size), weights_only=False)
    memories = average_explanations(saved["records"])
    by_patient = {(int(data.seed), data.severity): data for data in splits["test"]}
    rng = np.random.default_rng(0)
    date, commit = datetime.now().isoformat(timespec="seconds"), code_version()
    rows = []

    def add(part, measure, ranking, value, count):
        rows.append({"date": date, "commit": commit, "leak": args.leak,
                     "first_seed": args.first_seed, "edge_size": args.edge_size, "part": part,
                     "measure": measure, "ranking": ranking, "value": value, "memories": count})

    print(f"{len(memories)} explained memories, leak {args.leak}, block {args.first_seed}, "
          f"edge_size {args.edge_size}; answer key ...", flush=True)
    key_of = answer_key(graph, splits["test"], memories, args.leak, saved["links"])

    # 1. Honest?
    changed, off, with_key = honesty(model, by_patient, memories, key_of, rng)
    print("\n1. Honest? Share of memories whose label changes when the top k links are taken off")
    print(f"  {'ranking':<18}" + "".join(f"{f'top {k}':>8}" for k in TOP_K))
    for name in ("GNNExplainer", "random", "own links first"):
        print(f"  {name:<18}" + "".join(f"{changed[name, k]:>8.2f}" for k in TOP_K))
        for k in TOP_K:
            add("honesty", f"necessity top {k}", name, changed[name, k], len(memories))
    print(f"  taking off its decisive links changes the label of {off['answer key']:.0%} of the "
          f"{with_key} memories that have one; as many random links {off['random']:.0%}, "
          f"as many random own links {off['random own']:.0%}")
    for name, value in off.items():
        add("honesty", "decisive links off", name, value, with_key)

    # 2. Right links?
    hits, aucs, by_label, own_hits, count, own_count = agreement(by_patient, memories, key_of, rng)
    print(f"\n2. Right links? {count} memories with a decisive link the model can see")
    print(f"  {'ranking':<18}{'hit@1':>8}{'ROC-AUC':>9}"
          + "".join(f"{f'hit@1 {label}':>18}" for label in TARGET_LABELS))
    for name in hits:
        print(f"  {name:<18}{hits[name]:>8.2f}{aucs[name]:>9.2f}"
              + "".join(f"{by_label[name][label]:>18.2f}" for label in range(len(TARGET_LABELS))))
        add("agreement", "hit@1", name, hits[name], count)
        add("agreement", "ROC-AUC", name, aucs[name], count)
        for label_id, label in enumerate(TARGET_LABELS):
            add("agreement", f"hit@1 {label}", name, by_label[name][label_id], count)
    print(f"  among own links only ({own_count} memories): "
          f"GNNExplainer {own_hits['GNNExplainer']:.2f}, random {own_hits['random']:.2f}")
    for name, value in own_hits.items():
        add("agreement", "hit@1 own links", name, value, own_count)

    # 3. Which inputs?
    shuffled = permutation_importance(model, splits["test"], args.repeats, rng)
    explained = explainer_group_scores(memories)
    print("\n3. Which inputs? Share of unasked memories whose label changes when a group is "
          "shuffled, next to GNNExplainer's score of the memory's own inputs")
    print(f"  {'group':<10}{'shuffled':>10}{'GNNExplainer':>14}   simulator")
    for group, role in PERMUTED_GROUPS.items():
        score = explained[group][0] if group != "tries" else None
        cell = f"{score:.2f}" if score is not None else "-"
        print(f"  {group:<10}{shuffled[group]:>10.2f}{cell:>14}   {role}")
        add("inputs", "changed when shuffled", group, shuffled[group], len(splits["test"]))
        if score is not None:
            add("inputs", "GNNExplainer own input score", group, score, explained[group][1])

    # 4. Sanity check
    if args.sanity:
        correlation = sanity_check(model, by_patient, memories, args.edge_size, rng)
        print(f"\n4. Sanity check: rank correlation of link scores, trained vs untrained model: "
              f"{correlation:.2f} (near 0 means the explanations come from what the model learned)")
        add("sanity", "rank correlation with untrained model", "GNNExplainer", correlation, 30)

    append_rows(RESULTS, rows, COLUMNS)
    print(f"\nappended {len(rows)} rows to {RESULTS}")


if __name__ == "__main__":
    main()
