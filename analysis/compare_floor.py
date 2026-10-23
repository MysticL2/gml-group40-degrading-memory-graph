"""Compares recency_floor settings: are normal memories lost, while important ones stay, old and new?

Run from the repo root: python analysis/compare_floor.py
"""
import sys

sys.path.insert(0, "src")

import numpy as np

from load_graph import load_graph
from simulator import Simulator, add_importance

RUNS = 20

g = add_importance(load_graph())
nodes = list(g)

# old = the oldest third of sessions, important = in a reviewed episode
sessions = np.array([g.nodes[node]["session"] for node in nodes])
old = sessions <= np.percentile(sessions, 100 / 3)
important = np.array([g.nodes[node]["episode"] is not None for node in nodes])
print(f"{old.sum()} old memories ({(old & important).sum()} important), "
      f"{(~old).sum()} newer memories ({(~old & important).sum()} important)\n")

print("| recency_floor | severity | lost: old normal | lost: old important | lost: newer normal "
      "| lost: newer important |")
print("|---|---|---|---|---|---|")
for floor in (0.1, 0.3, 0.5):
    sim = Simulator(g, recency_floor=floor)
    for severity in ("mild", "medium", "severe"):
        rows = []
        for seed in range(RUNS):
            labels = sim.run(severity, seed).labels
            lost = np.array([labels[node] == "lost" for node in nodes])
            rows.append([lost[old & ~important].mean(), lost[old & important].mean(),
                         lost[~old & ~important].mean(), lost[~old & important].mean()])
        shares = " | ".join(f"{share:.0f}%" for share in 100 * np.mean(rows, axis=0))
        print(f"| {floor} | {severity} | {shares} |")