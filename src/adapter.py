"""Freeze one person's healthy graph to files, and load it back without spaCy or Sentence-BERT.

The graph is built live from the dataset (load_graph + add_importance), and spaCy and Sentence-BERT
can give slightly different results on different machines. Freezing it once and committing the
files means every run and every teammate uses exactly the same map, and loading takes a second
instead of ~30.

Freeze (run from the main folder, once, and again only when the graph rules change):
    python src/adapter.py                   # Calvin
    python src/adapter.py Melanie conv-26

Load from another script in src/:
    from adapter import load_frozen
    g = load_frozen("Calvin", "conv-50")    # the same graph as add_importance(load_graph(...))

Files in outputs/frozen/<conv>_<person>/ (the data contract of CLAUDE.md section 4):
    nodes.csv        one row per memory: node_id, person, text, session, turn, route, mentions,
                     episode, has_question, and the extra columns the simulator and viewer read:
                     date, turns, questions, role, retold, significance
    edges.csv        one row per link: src, dst, conv, term, topic, conv_w, term_w, topic_w, and
                     terms, term_kind for term links
    embeddings.npy   the 384 numbers of each memory, row i = node_id i

node_id is only for joining. It is in age order, so it must never be a model feature.
"""
import csv
import json
import os
import sys

import networkx as nx
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))

FROZEN = os.path.join(os.path.dirname(__file__), "..", "outputs", "frozen")

# the link types in the order build_graph.build() adds them, with their column names
LINK_TYPES = (("conversation", "conv"), ("term", "term"), ("topic", "topic"))

NODE_COLUMNS = ("node_id", "person", "text", "session", "turn", "route", "mentions", "episode",
                "has_question", "date", "turns", "questions", "role", "retold", "significance")
EDGE_COLUMNS = ("src", "dst", "conv", "term", "topic", "conv_w", "term_w", "topic_w", "terms",
                "term_kind")


def folder(name, conv):
    """outputs/frozen/<conv>_<name>/"""
    return os.path.join(FROZEN, f"{conv}_{name}")


def link_order(g):
    """The links in an order that, when added one by one, gives every memory its neighbours in the
    same order as in g. The simulator walks neighbours in that order, and when two tellings of a
    story are reached in the same step, the first one decides the cue of the others. Returns a list
    of (node_a, node_b) as in g.edges."""
    key = {frozenset(link): link for link in g.edges}
    before = nx.DiGraph()
    before.add_nodes_from(key)
    for node in g:
        incident = [frozenset((node, neighbour)) for neighbour in g.adj[node]]
        before.add_edges_from(zip(incident, incident[1:]))
    position = {link: index for index, link in enumerate(key)}
    order = nx.lexicographical_topological_sort(before, key=position.get)
    return [key[link] for link in order]


def freeze(g, path):
    """Writes the graph g (from load_graph + add_importance) to nodes.csv, edges.csv and
    embeddings.npy in path, in an order that load() turns back into the same graph."""
    os.makedirs(path, exist_ok=True)
    nodes = list(g.nodes)
    if nodes != list(range(len(nodes))):
        raise ValueError("node ids must be 0, 1, 2, ... so row i of embeddings.npy is node i")

    with open(os.path.join(path, "nodes.csv"), "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(NODE_COLUMNS)
        for node in nodes:
            a = g.nodes[node]
            # people without reviewed episodes have no importance values: nothing is important
            episode = a.get("episode")
            writer.writerow([
                node, g.graph["speaker"], a["text"], a["session"], min(a["turns"])[1],
                a.get("label") or "", a.get("mentions", 1),
                "" if episode is None else episode, int(bool(a["questions"])),
                a.get("date") or "", json.dumps(a["turns"]), json.dumps(a["questions"]),
                a.get("role") or "", int(a.get("retold", False)), a.get("significance", 1),
            ])

    with open(os.path.join(path, "edges.csv"), "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(EDGE_COLUMNS)
        for node_a, node_b in link_order(g):
            a = g.edges[node_a, node_b]
            types = a["types"]
            flags = [int(kind in types) for kind, _ in LINK_TYPES]
            weights = [types.get(kind, 0) for kind, _ in LINK_TYPES]
            writer.writerow([node_a, node_b, *flags, *weights,
                             json.dumps(a.get("terms", [])), a.get("term_kind", "")])

    np.save(os.path.join(path, "embeddings.npy"),
            np.stack([np.asarray(g.nodes[node]["embedding"]) for node in nodes]))


def load(path, conv):
    """Reads a frozen graph back into a networkx graph with the same attributes, in the same
    order, as add_importance(load_graph(...)). Returns the graph."""
    vectors = np.load(os.path.join(path, "embeddings.npy"))
    with open(os.path.join(path, "nodes.csv"), newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise ValueError(f"{path}/nodes.csv has no memories")

    g = nx.Graph(conv=conv, speaker=rows[0]["person"])
    for row in rows:
        node = int(row["node_id"])
        g.add_node(
            node,
            text=row["text"],
            session=int(row["session"]),
            turns=[tuple(turn) for turn in json.loads(row["turns"])],
            date=row["date"] or None,
            label=row["route"] or None,
            embedding=vectors[node],
            questions=json.loads(row["questions"]),
            episode=int(row["episode"]) if row["episode"] else None,
            role=row["role"] or None,
            retold=row["retold"] == "1",
            mentions=int(row["mentions"]),
            significance=int(row["significance"]),
        )

    with open(os.path.join(path, "edges.csv"), newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            types = {kind: float(row[f"{column}_w"]) for kind, column in LINK_TYPES
                     if row[column] == "1"}
            extra = {}
            if "term" in types:
                extra = {"terms": json.loads(row["terms"]), "term_kind": row["term_kind"]}
            g.add_edge(int(row["src"]), int(row["dst"]), types=types, **extra)
    return g


def load_frozen(name="Calvin", conv="conv-50"):
    """The frozen graph of one person. Freeze it first with python src/adapter.py."""
    path = folder(name, conv)
    if not os.path.exists(os.path.join(path, "nodes.csv")):
        raise FileNotFoundError(f"no frozen graph in {path}; run: python src/adapter.py {name} {conv}")
    return load(path, conv)


if __name__ == "__main__":
    from load_graph import load_graph
    from simulator import add_importance

    g = load_graph(*sys.argv[1:3])
    try:
        g = add_importance(g)
    except FileNotFoundError:
        print("no reviewed episodes for", g.graph["speaker"], "so no memory is marked important")
    path = folder(g.graph["speaker"], g.graph["conv"])
    freeze(g, path)
    print(g.graph["speaker"], ":", len(g), "memories,", g.number_of_edges(), "links, saved to",
          os.path.normpath(path))
