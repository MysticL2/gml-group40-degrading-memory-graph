"""Convert simulator runs into PyG data objects for task 2: which links still work.

One :class:`torch_geometric.data.Data` object represents one simulated patient. It holds the
task 1 inputs (the memory features and the healthy links, from ``gcn_data.run_to_data``) plus one
row per healthy link: its six healthy features and whether it still works.

Model inputs are only ``x``, ``edge_index``, ``link_index`` and ``link_attr``. The link features
come from the healthy graph: which types a link has and their weights. The simulator's combined
link weight is left out on purpose, since it is the simulator's own formula. ``link_y``, ``hops``
and ``story_index`` are hidden targets, used for the loss and for scoring the cue ranking only.
"""

import torch

from gcn_data import run_to_data


LINK_TYPES = ("conversation", "term", "topic")
# 3 type flags + 3 type weights
NUM_LINK_FEATURES = 2 * len(LINK_TYPES)
# hops of a memory that no chain reaches, larger than any real chain
UNREACHABLE = float("inf")


def make_link_attr(g):
    """Return the healthy links and their features, in the order of ``g.edges``.

    ``link_index`` has shape [2, L] and holds row positions. ``link_attr`` has shape [L, 6]:
    the conversation, term and topic flags, then their weights. Conversation weights are always
    1, topic weights are cosines between 0.5 and 1, and term weights (sums of rarity scores that
    can exceed 10) are divided by the largest term weight in the graph, so all lie in 0-1.
    """
    node_ids = sorted(g.nodes)
    position = {node_id: index for index, node_id in enumerate(node_ids)}
    term_weights = [types["term"] for _, _, types in g.edges(data="types") if "term" in types]
    largest_term = max(term_weights, default=1.0)

    pairs, rows = [], []
    for source, target, types in g.edges(data="types"):
        unknown = set(types) - set(LINK_TYPES)
        if unknown:
            raise ValueError(f"link ({source}, {target}) has unknown types: {sorted(unknown)}")
        flags = [float(kind in types) for kind in LINK_TYPES]
        weights = [float(types.get(kind, 0.0)) for kind in LINK_TYPES]
        weights[LINK_TYPES.index("term")] /= largest_term
        pairs.append((position[source], position[target]))
        rows.append(flags + weights)

    if not pairs:
        return (
            torch.empty((2, 0), dtype=torch.long),
            torch.empty((0, NUM_LINK_FEATURES), dtype=torch.float32),
        )
    return (
        torch.tensor(pairs, dtype=torch.long).t().contiguous(),
        torch.tensor(rows, dtype=torch.float32),
    )


def run_to_link_data(g, run, seed, story):
    """Convert one simulator result into one link-status graph.

    ``story`` is ``Simulator.story``: each memory's story, so the cue ranking can skip links
    between two tellings of the same story.
    """
    node_ids = sorted(g.nodes)
    position = {node_id: index for index, node_id in enumerate(node_ids)}
    missing = [key for key in ("link_labels", "hops") if not hasattr(run, key)]
    if missing:
        raise ValueError(f"simulator run is missing fields: {missing}")

    data = run_to_data(g, run, seed)
    data.link_index, data.link_attr = make_link_attr(g)

    labels = []
    for source, target in g.edges:
        label = run.link_labels.get(tuple(sorted((source, target))))
        if label not in ("working", "broken"):
            raise ValueError(f"link ({source}, {target}) has no working/broken label")
        labels.append(float(label == "working"))
    data.link_y = torch.tensor(labels, dtype=torch.float32)

    revealed = data.revealed
    data.link_observed = revealed[data.link_index[0]] | revealed[data.link_index[1]]

    # 0 for accessible, the chain length for hard, unreachable for lost
    hops = []
    for node_id in node_ids:
        label = run.labels[node_id]
        if label == "accessible":
            hops.append(0.0)
        elif label == "hard":
            hops.append(float(run.hops[node_id]))
        else:
            hops.append(UNREACHABLE)
    data.hops = torch.tensor(hops, dtype=torch.float32)

    # the row of the first memory of each memory's story; PyG shifts it when graphs are batched
    data.story_index = torch.tensor(
        [position[story[node_id][0]] for node_id in node_ids], dtype=torch.long
    )

    if not torch.isfinite(data.link_attr).all():
        raise ValueError("link features contain NaN or infinite values")
    return data


def make_link_splits(
    g,
    n_runs=50,
    fractions=(0.6, 0.2, 0.2),
    first_seed=0,
    severities=None,
    **simulator_settings,
):
    """Generate deterministic train/validation/test link graphs, split by patient.

    The same split as ``gcn_data.make_splits``: one seed is one simulated patient, and every
    severity of a patient stays in the same split.
    """
    from simulator import SEVERITY, Simulator, split_seeds

    severity_names = tuple(SEVERITY) if severities is None else tuple(severities)
    if not severity_names:
        raise ValueError("at least one severity is required")
    unknown = set(severity_names) - set(SEVERITY)
    if unknown:
        raise ValueError(f"unknown severities: {sorted(unknown)}")

    simulator = Simulator(g, **simulator_settings)
    seeds_by_split = split_seeds(n_runs, fractions=fractions, first=first_seed)
    return {
        split: [
            run_to_link_data(g, simulator.run(severity, seed), seed, simulator.story)
            for seed in seeds
            for severity in severity_names
        ]
        for split, seeds in seeds_by_split.items()
    }
