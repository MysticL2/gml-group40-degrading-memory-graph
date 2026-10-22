"""Convert healthy memory graphs and simulator runs into PyG data objects.

One :class:`torch_geometric.data.Data` object represents one simulated
patient. The healthy graph and static memory features stay the same between
runs; the revealed recall results and hidden target labels change.

Only information available to the model is placed in ``data.x``. Simulator
internals such as damage, cause, hops, and broken edges must never be added as
input features.
"""

import torch
import torch.nn.functional as F
from torch_geometric.data import Data


EMBEDDING_DIM = 384
ROUTE_TYPES = ("verbal", "emotional", "sensory", "musical")
ROUTE_TO_ID = {name: index for index, name in enumerate(ROUTE_TYPES)}

# 384 embedding + 4 route + session + mentions + retold + answer + revealed
NUM_NODE_FEATURES = EMBEDDING_DIM + len(ROUTE_TYPES) + 5
ANSWER_FRACTION_COLUMN = NUM_NODE_FEATURES - 2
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

    The last two columns are the visible recall answer fraction and an
    observation mask. An unrevealed answer is always encoded as ``0, 0``;
    its hidden answer count is never read into the feature matrix.
    """
    node_ids = sorted(g.nodes)
    max_session = max((g.nodes[i]["session"] for i in node_ids), default=1)
    max_mentions = max((g.nodes[i].get("mentions", 1) for i in node_ids), default=1)
    tries = run["settings"]["tries"]

    if tries <= 0:
        raise ValueError("simulator setting 'tries' must be positive")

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
                float(node.get("group") is not None),
            ],
            dtype=torch.float32,
        )

        revealed = bool(run["revealed"][node_id])
        answer_fraction = run["answers"][node_id] / tries if revealed else 0.0
        recall_features = torch.tensor(
            [answer_fraction, float(revealed)], dtype=torch.float32
        )

        rows.append(
            torch.cat((embedding, route, healthy_features, recall_features))
        )

    if not rows:
        return torch.empty((0, NUM_NODE_FEATURES), dtype=torch.float32)
    return torch.stack(rows)


def run_to_data(g, run):
    """Convert one simulator result into one node-classification graph."""
    node_ids = sorted(g.nodes)
    missing = [
        key
        for key in ("seed", "settings", "y", "answers", "revealed")
        if key not in run
    ]
    if missing:
        raise ValueError(f"simulator run is missing fields: {missing}")

    for field in ("y", "answers", "revealed"):
        absent = set(node_ids) - set(run[field])
        if absent:
            raise ValueError(
                f"simulator field {field!r} is missing nodes: {sorted(absent)}"
            )

    data = Data(
        x=make_node_features(g, run),
        edge_index=make_edge_index(g),
        y=torch.tensor([run["y"][i] for i in node_ids], dtype=torch.long),
        revealed=torch.tensor(
            [run["revealed"][i] for i in node_ids], dtype=torch.bool
        ),
        node_id=torch.tensor(node_ids, dtype=torch.long),
    )
    data.seed = torch.tensor([run["seed"]], dtype=torch.long)

    if data.y.numel() and (data.y.min() < 0 or data.y.max() > 2):
        raise ValueError("target labels must be 0 (accessible), 1 (hard), or 2 (lost)")
    if not torch.isfinite(data.x).all():
        raise ValueError("node features contain NaN or infinite values")
    return data


def make_splits(g, n_runs=50, fractions=(0.6, 0.2, 0.2), first_seed=0, **settings):
    """Generate deterministic train/validation/test graph collections.

    The import is deliberately local: this module and its unit tests remain
    usable while the simulator PR is being developed separately.
    """
    from simulate import simulate, split_seeds

    seeds_by_split = split_seeds(n_runs, fractions=fractions, first=first_seed)
    return {
        split: [run_to_data(g, simulate(g, seed, **settings)) for seed in seeds]
        for split, seeds in seeds_by_split.items()
    }
