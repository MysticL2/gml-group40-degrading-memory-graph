"""Compares simulator settings: is the order from the literature kept?

    old important < old normal < newer important < newer normal (share of memories lost)

Old means the oldest third of sessions. A story's age is its first telling, as in the simulator.
Run from the repo root: python analysis/compare_settings.py
"""
import sys

sys.path.insert(0, "src")

import numpy as np

from load_graph import load_graph
from simulator import Simulator, add_importance

RUNS = 20

# the settings to compare, the first is the current default
SETTINGS = [
    {"recency_floor": 0.1, "t_retold": 0.3},
    {"recency_floor": 0.1, "t_retold": 0.2},
    {"recency_floor": 0.1, "t_retold": 0.1},
    {"recency_floor": 0.3, "t_retold": 0.3},
    {"recency_floor": 0.5, "t_retold": 0.3},
    # more spreading along links (Branch 2: the GCN only beat the baselines at leak 0.6)
    {"recency_floor": 0.1, "t_retold": 0.3, "leak": 0.6},
]

g = add_importance(load_graph())
nodes = list(g)

# each memory's age is the session of its story's first telling
story = Simulator(g).story
sessions = np.array([min(g.nodes[member]["session"] for member in story[node]) for node in nodes])
old = sessions <= np.percentile(sessions, 100 / 3)
important = np.array([g.nodes[node]["episode"] is not None for node in nodes])
print(f"{old.sum()} old memories ({(old & important).sum()} important), "
      f"{(~old).sum()} newer memories ({(~old & important).sum()} important)\n")

print("| settings | severity | lost: old important | lost: old normal | lost: newer important "
      "| lost: newer normal | order kept |")
print("|---|---|---|---|---|---|---|")
for settings in SETTINGS:
    sim = Simulator(g, **settings)
    name = ", ".join(f"{key} {value}" for key, value in settings.items())
    for severity in ("mild", "medium", "severe"):
        rows = []
        for seed in range(RUNS):
            labels = sim.run(severity, seed).labels
            lost = np.array([labels[node] == "lost" for node in nodes])
            rows.append([lost[old & important].mean(), lost[old & ~important].mean(),
                         lost[~old & important].mean(), lost[~old & ~important].mean()])
        shares = 100 * np.mean(rows, axis=0)
        kept = "yes" if all(np.diff(shares) >= 0) else "no"
        cells = " | ".join(f"{share:.0f}%" for share in shares)
        print(f"| {name} | {severity} | {cells} | {kept} |")