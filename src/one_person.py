"""Build, summarise, save and draw the memory graph of one speaker.

Run from the main folder:
    python src/one_person.py                 (Caroline)
    python src/one_person.py Melanie
    python src/one_person.py John conv-41    (the name John appears in three conversations)
Saves outputs/<conv>_<speaker>.json, and the pictures outputs/figures/<conv>_<speaker>.png and,
if labels exist, outputs/figures/<conv>_<speaker>_labels.png
"""
import json
import os
import sys
from collections import Counter

import matplotlib.pyplot as plt
import networkx as nx

sys.path.insert(0, os.path.dirname(__file__))
from build_graph import EDGE_TYPES, attempts, build
from load_locomo import find_person

ROUTE_TYPES = ["verbal", "emotional", "sensory", "musical"]
LINK_COLORS = {"conversation": "#4477AA", "term": "#AA3377", "topic": "#228833"}
LINK_WIDTHS = {"conversation": 3.4, "term": 1.6, "topic": 0.7}  # wide below, thin on top, so a link with several types shows each colour
LABEL_COLORS = {"verbal": "#9AA0A6", "emotional": "#D55E00", "sensory": "#0072B2", "musical": "#009E73"}


def load_labels(person):
    """Read the labels made by label_types.py, or {} if there are none yet."""
    path = os.path.join("outputs", "labels_qwen3", f"{person['conv']}_{person['speaker']}.json")
    if not os.path.exists(path):
        return {}
    with open(path) as f:
        return {int(i): labels for i, labels in json.load(f).items()}


def summary(g, att, labels):
    n = g.number_of_nodes()
    m = g.number_of_edges()
    degrees = [d for _, d in g.degree()]
    largest = max(len(piece) for piece in nx.connected_components(g))
    print(f"Memories (nodes):        {n}")
    print(f"Links (edges):           {m}")
    print(f"Links per memory:        average {2 * m / n:.1f}, highest {max(degrees)}, lowest {min(degrees)}")
    print(f"Separate pieces:         {nx.number_connected_components(g)} (largest holds {100 * largest / n:.0f}% of memories)")
    print(f"Memories with no links:  {sum(1 for d in degrees if d == 0)}")

    print("Links by type:")
    for t in EDGE_TYPES:
        count = sum(1 for _, _, d in g.edges(data=True) if t in d["types"])
        print(f"  {t:<13}{count}")
    kinds = Counter(d["term_kind"] for _, _, d in g.edges(data=True) if "term_kind" in d)
    print(f"Term links by kind:      entity {kinds['entity']}, concept {kinds['concept']}, both {kinds['both']}")
    print(f"Links with several types: {sum(1 for _, _, d in g.edges(data=True) if len(d['types']) > 1)}")

    if labels:
        counts = Counter(l for i in g for l in labels.get(i, []))
        print("Memories by route label:")
        for t in ROUTE_TYPES:
            print(f"  {t:<13}{counts[t]}")
    else:
        print("No route labels yet: run python src/label_types.py first")

    reached = {i for a in att for i in a["targets"]}
    print(f"Questions pointing to a memory: {len(att)}")
    print(f"Memories with at least one question: {len(reached)} of {n} ({100 * len(reached) / n:.0f}%)")


def save(g, att, labels, path):
    data = {
        "conv": g.graph["conv"],
        "speaker": g.graph["speaker"],
        "nodes": [{"id": i, **d, "route_types": labels.get(i, [])} for i, d in g.nodes(data=True)],
        "edges": [{"source": a, "target": b, **d} for a, b, d in g.edges(data=True)],  # types, and terms + term_kind on term links
        "attempts": att,
    }
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=1)


def draw_links(g, pos, path):
    """Picture 1: links coloured by type, memories coloured by session."""
    plt.figure(figsize=(9, 7))
    for t in EDGE_TYPES:
        edges = [(a, b) for a, b, d in g.edges(data=True) if t in d["types"]]
        nx.draw_networkx_edges(g, pos, edgelist=edges, edge_color=LINK_COLORS[t], width=LINK_WIDTHS[t],
                               label=f"{t} ({len(edges)})")
    sessions = [g.nodes[i]["session"] for i in g]
    dots = nx.draw_networkx_nodes(g, pos, node_size=45, node_color=sessions, cmap="viridis")
    plt.colorbar(dots, label="session (earlier to later)", shrink=0.7)
    plt.legend(title="link type (a link with several types shows each colour)", loc="upper center",
               bbox_to_anchor=(0.5, 0.0), ncol=len(EDGE_TYPES), frameon=False)  # below the plot, clear of the memories
    plt.title(f"Memory graph: {g.graph['speaker']}, {g.number_of_nodes()} memories, {g.number_of_edges()} links")
    finish(path)


def draw_labels(g, pos, labels, path):
    """Picture 2: memories coloured by route label, links in light grey."""
    plt.figure(figsize=(9, 7))
    nx.draw_networkx_edges(g, pos, edge_color="#CCCCCC", width=0.8)
    for t in ROUTE_TYPES:
        members = [i for i in g if labels.get(i, ["verbal"])[0] == t]
        nx.draw_networkx_nodes(g, pos, nodelist=members, node_size=60, node_color=LABEL_COLORS[t],
                               label=f"{t} ({len(members)})")
    plt.legend(title="route label", loc="upper left", frameon=False)
    plt.title(f"Route labels: {g.graph['speaker']}, {g.number_of_nodes()} memories")
    finish(path)


def finish(path):
    plt.axis("off")
    plt.tight_layout()
    plt.savefig(path, dpi=160)
    plt.close()
    print("Saved", path)


if __name__ == "__main__":
    name = sys.argv[1] if len(sys.argv) > 1 else "Caroline"
    conv = sys.argv[2] if len(sys.argv) > 2 else None
    person = find_person(name, conv)

    g = build(person)
    att = attempts(person)
    labels = load_labels(person)

    print(f"{person['speaker']} ({person['conv']})")
    summary(g, att, labels)

    name = f"{person['conv']}_{person['speaker']}"
    os.makedirs(os.path.join("outputs", "figures"), exist_ok=True)
    save(g, att, labels, os.path.join("outputs", name + ".json"))
    print("Saved", os.path.join("outputs", name + ".json"))
    base = os.path.join("outputs", "figures", name)

    pos = nx.spring_layout(g, seed=0, k=0.35)  # one layout, so both pictures match
    draw_links(g, pos, base + ".png")
    if labels:
        draw_labels(g, pos, labels, base + "_labels.png")