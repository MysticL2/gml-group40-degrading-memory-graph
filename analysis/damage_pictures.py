import os
import sys

import matplotlib.pyplot as plt
import networkx as nx

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from load_graph import load_graph
from simulator import Simulator, add_importance

FIGURES = os.path.join("outputs", "figures")
COLOURS = {"accessible": "#0072B2", "hard": "#E69F00", "lost": "#3B3B3B"}


def draw(ax, g, pos, labels, broken, title):
    """Memories coloured by label, working links in grey and broken links dotted."""
    working = [link for link in g.edges if link not in broken]
    nx.draw_networkx_edges(g, pos, edgelist=working, edge_color="#BBBBBB", ax=ax,
                           label=f"working link ({len(working)})")
    nx.draw_networkx_edges(g, pos, edgelist=list(broken), edge_color="#BBBBBB", style=":", ax=ax,
                           label=f"broken link ({len(broken)})")
    for label, colour in COLOURS.items():
        members = [node for node in g if labels[node] == label]
        nx.draw_networkx_nodes(g, pos, nodelist=members, node_size=60, node_color=colour, ax=ax,
                               label=f"{label} ({len(members)})")
    ax.legend(loc="upper left")
    ax.set_title(title)
    ax.axis("off")


if __name__ == "__main__":
    g = add_importance(load_graph())
    speaker = g.graph["speaker"]
    name = f"{g.graph['conv']}_{speaker}"

    # the same layout as src/one_person.py, so the pictures match
    pos = nx.spring_layout(g, seed=0, k=0.35)

    # the healthy graph, then one run per severity
    sim = Simulator(g)
    states = [("healthy", {node: "accessible" for node in g}, set())]
    for severity in ("mild", "medium", "severe"):
        run = sim.run(severity)
        states.append((severity, run.labels, run.broken))

    # one picture per state, the same size as the pictures of src/one_person.py
    os.makedirs(FIGURES, exist_ok=True)
    for state, labels, broken in states:
        fig, ax = plt.subplots(figsize=(9, 7), layout="tight")
        draw(ax, g, pos, labels, broken, f"{speaker}, {state}")
        fig.savefig(os.path.join(FIGURES, f"{name}_{state}.png"))
        plt.close(fig)

    # all four in one picture
    fig, axes = plt.subplots(2, 2, figsize=(16, 12.5), layout="tight")
    for ax, (state, labels, broken) in zip(axes.flat, states):
        draw(ax, g, pos, labels, broken, f"{speaker}, {state}")
    fig.savefig(os.path.join(FIGURES, f"{name}_damage.png"))
    print("saved the pictures to", FIGURES)
