"""Turn the healthy memory graph and the simulated patients into tensors for the graph transformer.

    from features import load_calvin, base_data, make_patients
    g = load_calvin()                      # healthy graph, cached in outputs/graphs/
    base = base_data(g)                    # the same for every patient
    patients = make_patients(g, range(500), base)

Node features x (fixed, the same for every patient), column by column (with GT_PCA_DIM = 32):
    0..31    text embedding reduced by PCA (fit on this graph), each column standardised
    32..35   route label one-hot: verbal, emotional, sensory, musical (all 0 if not labelled)
    36       session, scaled to [0, 1]
    37       session of the first telling (the age the simulator uses), scaled the same way
    38       position within its session (rank of its first line), scaled to [0, 1]
    39       mentions, scaled: (mentions - 1) / (largest mentions - 1)
    40       is retold (1 if it belongs to a retold group)
    41       has a dataset question
    42       isolated (no links)

Edge features (8, the same in both directions):
    0..2     link type multi-hot: conversation, term, topic
    3        term weight / largest term weight in the graph (0 if not a term link)
    4        topic cosine (0 if not a topic link)
    5..7     term kind one-hot: entity, concept, both (all 0 if not a term link)

pe: RWSE on the healthy graph, the chance a random walk is back home after 1..GT_RWSE_STEPS steps
(isolated memories get zeros).

Per patient: obs = [revealed, revealed * answers / 5], so unrevealed memories are all zeros. The other
per-patient fields (y, edge_y, revealed, hops, cut_off, cue_first, alive_dist, unit) are targets or for
evaluation only: alive_dist = steps to the nearest accessible memory on the surviving graph (-1 if none),
unit = index of the memory's unit in list(simulate.units(g)).
"""
import os
import pickle
import sys

import networkx as nx
import numpy as np
import torch
from sklearn.decomposition import PCA
from torch_geometric.data import Data

sys.path.insert(0, os.path.dirname(__file__))
from config import GT_PCA_DIM, GT_RWSE_STEPS, SEED
from one_person import ROUTE_TYPES
from simulate import simulate, surviving_graph, units

LINK_TYPES = ["conversation", "term", "topic"]
TERM_KINDS = ["entity", "concept", "both"]

NODE_DIM = GT_PCA_DIM + len(ROUTE_TYPES) + 7
EDGE_DIM = len(LINK_TYPES) + 2 + len(TERM_KINDS)
OBS_DIM = 2
PE_DIM = GT_RWSE_STEPS

CACHE = os.path.join(os.path.dirname(__file__), "..", "outputs", "graphs", "conv-50_Calvin.pkl")


def load_calvin(cache=True):
    """Calvin's healthy graph with the retold groups. Built once (about a minute), then read from the cache."""
    if cache and os.path.exists(CACHE):
        with open(CACHE, "rb") as f:
            return pickle.load(f)
    from load_graph import load_graph
    from retold import add_retold

    g = add_retold(load_graph("Calvin"))
    if cache:
        os.makedirs(os.path.dirname(CACHE), exist_ok=True)
        with open(CACHE, "wb") as f:
            pickle.dump(g, f)
    return g


def scale(values):
    """Min-max scale to [0, 1]; all zeros if every value is the same."""
    values = np.asarray(values, dtype=float)
    span = values.max() - values.min()
    return (values - values.min()) / span if span > 0 else np.zeros_like(values)


def text_features(g, nodes):
    """PCA of the text embeddings, fit on this graph, then zero mean and unit variance per column."""
    emb = np.stack([np.asarray(g.nodes[i]["embedding"], dtype=float) for i in nodes])
    z = PCA(n_components=GT_PCA_DIM, random_state=SEED).fit_transform(emb)
    z = z - z.mean(axis=0)
    std = z.std(axis=0)
    return z / np.where(std > 0, std, 1.0)


def first_line(node):
    return min(line for _, line in node["turns"]) if node.get("turns") else 0


def node_features(g, nodes):
    """The fixed node features, one row per memory (see the module docstring for the columns)."""
    n = len(nodes)
    route = np.zeros((n, len(ROUTE_TYPES)))
    for r, i in enumerate(nodes):
        label = g.nodes[i].get("label")
        if label is not None:
            route[r, ROUTE_TYPES.index(label)] = 1

    session = np.array([g.nodes[i]["session"] for i in nodes], dtype=float)
    lo, hi = session.min(), session.max()
    span = hi - lo if hi > lo else 1.0
    groups = {}
    for i in nodes:
        if g.nodes[i].get("group") is not None:
            groups.setdefault(g.nodes[i]["group"], []).append(g.nodes[i]["session"])
    first = np.array([min(groups[g.nodes[i]["group"]]) if g.nodes[i].get("group") is not None
                      else g.nodes[i]["session"] for i in nodes], dtype=float)

    # position within the session: rank of the first line among the memories of that session
    position = np.zeros(n)
    by_session = {}
    for r, i in enumerate(nodes):
        by_session.setdefault(g.nodes[i]["session"], []).append((first_line(g.nodes[i]), i, r))
    for members in by_session.values():
        members.sort()
        for rank, (_, _, r) in enumerate(members):
            position[r] = rank / (len(members) - 1) if len(members) > 1 else 0.0

    mentions = np.array([g.nodes[i].get("mentions", 1) for i in nodes], dtype=float)
    most = mentions.max()
    mentions = (mentions - 1) / (most - 1) if most > 1 else np.zeros(n)
    retold = np.array([g.nodes[i].get("group") is not None for i in nodes], dtype=float)
    question = np.array([len(g.nodes[i].get("questions", [])) > 0 for i in nodes], dtype=float)
    isolated = np.array([g.degree(i) == 0 for i in nodes], dtype=float)

    cols = [text_features(g, nodes), route, ((session - lo) / span)[:, None], ((first - lo) / span)[:, None],
            position[:, None], mentions[:, None], retold[:, None], question[:, None], isolated[:, None]]
    return np.concatenate(cols, axis=1)


def edge_features(g, links):
    """The 8 fixed features of each link (see the module docstring)."""
    term_max = max((g.edges[e]["types"].get("term", 0) for e in links), default=0) or 1.0
    out = np.zeros((len(links), EDGE_DIM))
    for r, (a, b) in enumerate(links):
        edge = g.edges[a, b]
        types = edge["types"]
        for k, t in enumerate(LINK_TYPES):
            out[r, k] = t in types
        if "term" in types:
            out[r, 3] = types["term"] / term_max
            if edge.get("term_kind") in TERM_KINDS:
                out[r, 5 + TERM_KINDS.index(edge["term_kind"])] = 1
        out[r, 4] = types.get("topic", 0)
    return out


def rwse(g, nodes, steps=GT_RWSE_STEPS):
    """Random-walk return probabilities: pe[i, k-1] = (P^k)_ii with P = D^-1 A (no weights, no self loops)."""
    a = nx.to_numpy_array(g, nodelist=nodes, weight=None)
    np.fill_diagonal(a, 0)
    deg = a.sum(axis=1)
    p = a / np.where(deg > 0, deg, 1.0)[:, None]  # isolated rows stay all zeros
    out = np.zeros((len(nodes), steps))
    walk = np.eye(len(nodes))
    for k in range(steps):
        walk = walk @ p
        out[:, k] = np.diag(walk)
    return out


def und_links(g):
    """Each link once, (a, b) with a < b, in the same order as simulate()'s edge_y."""
    return sorted(tuple(sorted(e)) for e in g.edges())


def base_data(g):
    """The healthy graph as a PyG Data object: x, pe, both edge directions and the undirected links."""
    nodes = sorted(g)
    assert nodes == list(range(len(nodes))), "node ids must be 0..n-1 (they are the row indices)"
    links = und_links(g)
    und = torch.tensor(links, dtype=torch.long).reshape(-1, 2).t().contiguous()
    und_attr = torch.tensor(edge_features(g, links), dtype=torch.float)
    return Data(
        x=torch.tensor(node_features(g, nodes), dtype=torch.float),
        pe=torch.tensor(rwse(g, nodes), dtype=torch.float),
        edge_index=torch.cat([und, und.flip(0)], dim=1),
        edge_attr=torch.cat([und_attr, und_attr], dim=0),
        und_edge_index=und,
        und_edge_attr=und_attr,
        num_nodes=len(nodes),
    )


def first_cue_steps(g, run, alive=None):
    """{hard-to-reach memory: second memory of cue_path(g, run, memory)}. The same rule as cue_path
    (nearest accessible memory by (distance, id), path from single_source_dijkstra), but the surviving
    graph is built once per run instead of once per memory."""
    alive = surviving_graph(g, run["state"], run["edge_y"]) if alive is None else alive
    accessible = [i for i in g if run["y"][i] == 0]
    out = {}
    for i in sorted(g):
        if run["y"][i] != 1:
            continue
        dist, paths = nx.single_source_dijkstra(alive, i)
        best = min((j for j in accessible if j in dist), key=lambda j: (dist[j], j))
        out[i] = paths[best][1]
    return out


def alive_distances(g, run, alive):
    """{memory: steps to the nearest accessible memory on the surviving graph}, the same dist simulate() uses
    for the labels (links 1, retelling steps 0). Erased and cut-off memories are missing."""
    accessible = [i for i in g if run["state"][i] == "strong"]
    return nx.multi_source_dijkstra_path_length(alive, accessible) if accessible else {}


def unit_ids(g):
    """{memory: index of its unit in list(units(g))}; all tellings of a retold story share one id."""
    return {i: k for k, members in enumerate(units(g).values()) for i in members}


def patient_data(base, g, run):
    """One simulated patient: a copy of base plus the observation, the targets and the eval-only fields."""
    n = base.num_nodes
    nodes = range(n)
    keys = list(run["edge_y"])
    und = [tuple(p) for p in base.und_edge_index.t().tolist()]
    assert keys == und, "simulate()'s edge_y order no longer matches und_edge_index"

    revealed = torch.tensor([bool(run["revealed"][i]) for i in nodes])
    answers = torch.tensor([run["answers"][i] for i in nodes], dtype=torch.float)
    r = revealed.float()
    alive = surviving_graph(g, run["state"], run["edge_y"])
    cue = first_cue_steps(g, run, alive)
    dist = alive_distances(g, run, alive)
    unit = unit_ids(g)

    data = base.clone()
    data.obs = torch.stack([r, r * answers / 5], dim=1)
    data.y = torch.tensor([run["y"][i] for i in nodes], dtype=torch.long)
    data.edge_y = torch.tensor([run["edge_y"][k] for k in keys], dtype=torch.float)
    data.revealed = revealed
    data.hops = torch.tensor([run["hops"].get(i, -1) if run["y"][i] == 1 else -1 for i in nodes],
                             dtype=torch.long)
    data.cut_off = torch.tensor([run["cause"][i] == "cut_off" for i in nodes])
    data.cue_first = torch.tensor([cue.get(i, -1) for i in nodes], dtype=torch.long)
    data.alive_dist = torch.tensor([int(dist[i]) if i in dist else -1 for i in nodes], dtype=torch.long)
    data.unit = torch.tensor([unit[i] for i in nodes], dtype=torch.long)
    data.sim_seed = int(run["seed"])
    return data


def make_patients(g, seeds, base=None, **sim_settings):
    """One Data object per simulator seed."""
    base = base_data(g) if base is None else base
    return [patient_data(base, g, simulate(g, s, **sim_settings)) for s in seeds]


if __name__ == "__main__":
    g = load_calvin()
    base = base_data(g)
    print(base, "NODE_DIM", NODE_DIM, "EDGE_DIM", EDGE_DIM)
