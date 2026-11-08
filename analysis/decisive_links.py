"""How the true explanations (src/explain_truth.py) look on Calvin: how many memories have a
decisive link, how many they have, how far from the memory they are and what removing them does.
Changes nothing in the graph.

Run from the main folder:
python analysis/decisive_links.py
"""
import os
import sys
from collections import Counter

import networkx as nx
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from adapter import load_frozen
from explain_truth import MODEL_REACH, decisive_links, link_distance
from simulator import LABELS, SEVERITY, Simulator

# Patients per severity and leak
RUNS = 10

# The leaks the models are reported at
LEAKS = (0.3, 0.6)


def summarise(g, sim, severity):
    """The numbers of RUNS patients at one severity, printed as one block."""
    counts = {label: [] for label in LABELS}
    distances, changes = Counter(), Counter()
    lengths = dict(nx.all_pairs_shortest_path_length(g))

    # Count the decisive links of every memory, and where they are and what they change
    for seed in range(RUNS):
        run = sim.run(severity, seed)
        decisive = decisive_links(sim, run)
        for node in g.nodes:
            links = decisive.get(node, {})
            counts[run.labels[node]].append(len(links))
            for link, label in links.items():
                distances[link_distance(g, node, link, lengths[node])] += 1
                changes[f"{run.labels[node]} → {label}"] += 1

    print(f"\n{severity}")
    for label, values in counts.items():
        values = np.array(values)
        some = values[values > 0]
        print(f"  {label:<11}{len(values):>5} memories, {np.mean(values > 0):4.0%} with a decisive "
              f"link, {np.median(some) if len(some) else 0:.0f} of them (median) when they have one")

    total = sum(distances.values())
    reach = sum(count for distance, count in distances.items() if distance <= MODEL_REACH)
    print(f"  decisive links: {total}, own link {distances[0] / total:.0%}, within the model's "
          f"reach {reach / total:.0%}, by distance {dict(sorted(distances.items()))}")
    print("  removing one: " + ", ".join(f"{change} {count / total:.0%}"
                                          for change, count in changes.most_common()))


if __name__ == "__main__":
    g = load_frozen("Calvin", "conv-50")
    for leak in LEAKS:
        print(f"\n=== leak {leak}, {RUNS} patients per severity ===")
        sim = Simulator(g, leak=leak)
        for severity in SEVERITY:
            summarise(g, sim, severity)
