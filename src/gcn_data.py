"""Convert healthy memory graphs and simulator runs into PyG data objects.

One :class:`torch_geometric.data.Data` object represents one simulated
patient. The healthy graph and static memory features stay the same between
runs; the revealed recall results and hidden target labels change.

Only information available to the model is placed in ``data.x``. Simulator
internals such as damage, toughness, hops, and broken edges must never be added
as input features.
"""

import torch
import torch.nn.functional as F
from torch_geometric.data import Data


EMBEDDING_DIM = 384
ROUTE_TYPES = ("verbal", "emotional", "sensory", "musical")
ROUTE_TO_ID = {name: index for index, name in enumerate(ROUTE_TYPES)}
TARGET_LABELS = ("accessible", "hard", "lost")
TARGET_TO_ID = {name: index for index, name in enumerate(TARGET_LABELS)}
RECALL_RESULTS = ("free_recall", "cued_recall", "no_recall")

# 384 embedding + 4 route + session + mentions + retold + 3 recall fractions + revealed
NUM_NODE_FEATURES = EMBEDDING_DIM + len(ROUTE_TYPES) + 7
FREE_RECALL_COLUMN = NUM_NODE_FEATURES - 4
CUED_RECALL_COLUMN = NUM_NODE_FEATURES - 3
NO_RECALL_COLUMN = NUM_NODE_FEATURES - 2
REVEALED_COLUMN = NUM_NODE_FEATURES - 1


def make_edge_index(g):
    """Return both directions of every edge in the healthy graph.

    NetworkX stores each edge once because the memory graph is undirected.
    PyG message passing expects the source-to-target directions explicitly.
    Node ids are mapped to row positions so this also works for graphs whose
    ids are not consecutive integers.
    """
    node_ids = sorted(g.nodes)
    position = {node_id: index for index, node_id in enumerate(node_ids)}
    directed_edges = []

    for source, target in g.edges:
        a, b = position[source], position[target]
        directed_edges.extend(((a, b), (b, a)))

    if not directed_edges:
        return torch.empty((2, 0), dtype=torch.long)

    return torch.tensor(directed_edges, dtype=torch.long).t().contiguous()


def make_node_features(g, run):
    """Build the model-visible node feature matrix for one simulator run.

    The final four columns are the visible fractions of free recall, cued
    recall and no recall, followed by an observation mask. An unobserved
    memory is always encoded as ``0, 0, 0, 0``.
    """
    node_ids = sorted(g.nodes)
    max_session = max((g.nodes[i]["session"] for i in node_ids), default=1)
    max_mentions = max((g.nodes[i].get("mentions", 1) for i in node_ids), default=1)
    observed = set(run.observed)
    unknown = observed - set(node_ids)
    if unknown:
        raise ValueError(f"simulator observed unknown nodes: {sorted(unknown)}")
    if set(run.tries) != observed:
        raise ValueError("simulator tries must have exactly the observed nodes")

    rows = []
    for node_id in node_ids:
        node = g.nodes[node_id]
        embedding = torch.as_tensor(node["embedding"], dtype=torch.float32)
        if embedding.shape != (EMBEDDING_DIM,):
            raise ValueError(
                f"node {node_id} has embedding shape {tuple(embedding.shape)}, "
                f"expected ({EMBEDDING_DIM},)"
            )

        label = node.get("label")
        if label not in ROUTE_TO_ID:
            raise ValueError(f"node {node_id} has unknown route label {label!r}")
        route = F.one_hot(
            torch.tensor(ROUTE_TO_ID[label]), num_classes=len(ROUTE_TYPES)
        ).to(torch.float32)

        healthy_features = torch.tensor(
            [
                node["session"] / max(max_session, 1),
                node.get("mentions", 1) / max(max_mentions, 1),
                float(node.get("retold", False)),
            ],
            dtype=torch.float32,
        )

        revealed = node_id in observed
        if revealed:
            outcomes = run.tries[node_id]
            if not outcomes:
                raise ValueError(f"observed node {node_id} has no recall tries")
            invalid = set(outcomes) - set(RECALL_RESULTS)
            if invalid:
                raise ValueError(
                    f"observed node {node_id} has invalid recall results: {sorted(invalid)}"
                )
            recall = [
                outcomes.count(result) / len(outcomes)
                for result in RECALL_RESULTS
            ]
        else:
            recall = [0.0] * len(RECALL_RESULTS)
        recall_features = torch.tensor(recall + [float(revealed)], dtype=torch.float32)

        rows.append(
            torch.cat((embedding, route, healthy_features, recall_features))
        )

    if not rows:
        return torch.empty((0, NUM_NODE_FEATURES), dtype=torch.float32)
    return torch.stack(rows)


def run_to_data(g, run, seed):
    """Convert one simulator result into one node-classification graph."""
    node_ids = sorted(g.nodes)
    required = ("labels", "observed", "tries", "severity")
    missing = [key for key in required if not hasattr(run, key)]
    if missing:
        raise ValueError(f"simulator run is missing fields: {missing}")

    absent = set(node_ids) - set(run.labels)
    if absent:
        raise ValueError(f"simulator labels are missing nodes: {sorted(absent)}")
    invalid = set(run.labels.values()) - set(TARGET_LABELS)
    if invalid:
        raise ValueError(f"simulator has invalid target labels: {sorted(invalid)}")

    observed = set(run.observed)
    data = Data(
        x=make_node_features(g, run),
        edge_index=make_edge_index(g),
        y=torch.tensor(
            [TARGET_TO_ID[run.labels[i]] for i in node_ids], dtype=torch.long
        ),
        revealed=torch.tensor(
            [i in observed for i in node_ids], dtype=torch.bool
        ),
        node_id=torch.tensor(node_ids, dtype=torch.long),
    )
    data.seed = torch.tensor([seed], dtype=torch.long)
    data.severity = run.severity

    if not torch.isfinite(data.x).all():
        raise ValueError("node features contain NaN or infinite values")
    return data


def make_splits(
    g,
    n_runs=50,
    fractions=(0.6, 0.2, 0.2),
    first_seed=0,
    severities=None,
    **simulator_settings,
):
    """Generate deterministic train/validation/test graph collections.

    One seed represents one simulated patient. Every requested severity for a
    patient stays in the same split, preventing patient leakage.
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
            run_to_data(g, simulator.run(severity, seed), seed)
            for seed in seeds
            for severity in severity_names
        ]
        for split, seeds in seeds_by_split.items()
    }
