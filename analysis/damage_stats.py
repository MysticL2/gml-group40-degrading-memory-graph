import os
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from load_graph import load_graph
from simulator import SEVERITY, Simulator, add_importance, label_shares

RUNS = 20


def describe(g, run):
    """The numbers of one run, or of the healthy graph. Returns {name: number}."""
    nodes = list(g.nodes)
    damage = np.array([run.damage[node] for node in nodes])
    lost = np.array([run.labels[node] == "lost" for node in nodes])
    erased = damage >= run.erase_threshold
    retold = np.array([g.nodes[node]["retold"] for node in nodes])

    # the oldest and the newest third of the memories by session
    sessions = np.array([g.nodes[node]["session"] for node in nodes])
    oldest = sessions <= np.quantile(sessions, 1 / 3)
    newest = sessions > np.quantile(sessions, 2 / 3)

    # memories that have links, but not a single one that still works
    with_working_link = {node for link in run.strength if link not in run.broken for node in link}
    cut_off = sum(1 for node in nodes if g.degree(node) > 0 and node not in with_working_link)

    # stories told more than once whose tellings got different labels (shared fate should give 0)
    stories = {}
    for node in nodes:
        if g.nodes[node]["episode"] is not None:
            stories.setdefault(g.nodes[node]["episode"], []).append(run.labels[node])
    told_often = [labels for labels in stories.values() if len(labels) > 1]
    mixed = sum(1 for labels in told_often if len(set(labels)) > 1)

    return {
        **label_shares(run.labels),
        "damage": damage.mean(),
        "strength": np.mean(list(run.strength.values())),
        "broken": len(run.broken) / len(run.strength),
        "cut off": cut_off,
        "erased": erased.sum(),
        "no cue": (lost & ~erased).sum(),
        "damage oldest": damage[oldest].mean(),
        "damage newest": damage[newest].mean(),
        "lost oldest": lost[oldest].mean(),
        "lost newest": lost[newest].mean(),
        "damage retold": damage[retold].mean(),
        "damage other": damage[~retold].mean(),
        "mixed stories": mixed,
        "hops": np.mean(list(run.hops.values())) if run.hops else 0.0,
        "far": sum(1 for hops in run.hops.values() if hops > 1),
        "stories": len(told_often),
    }


def column(numbers, cue_threshold, runs=None):
    """One column of the table, from the mean numbers of its runs, and the range of the label
    shares over the runs when they are given. Returns {row: cell}."""
    shares = [round(100 * numbers[label]) for label in ("accessible", "hard", "lost")]
    ranges = "-"
    if runs is not None:
        ranges = " / ".join(f"{100 * runs[label].min():.0f}-{100 * runs[label].max():.0f}"
                            for label in ("accessible", "hard", "lost"))
    return {
        "accessible / hard / lost": " / ".join(map(str, shares)) + "%",
        "lowest-highest over the runs (%)": ranges,
        "mean damage": f"{numbers['damage']:.2f}",
        "mean link strength": f"{numbers['strength']:.2f}",
        f"broken links (strength below {cue_threshold})": f"{numbers['broken']:.0%}",
        "memories whose links all broke": f"{numbers['cut off']:.1f}",
        "lost memories that are erased / have no working cue":
            f"{numbers['erased']:.1f} / {numbers['no cue']:.1f}",
        "damage in the oldest vs newest third of sessions":
            f"{numbers['damage oldest']:.2f} / {numbers['damage newest']:.2f}",
        "lost in the oldest vs newest third of sessions":
            f"{100 * numbers['lost oldest']:.0f} / {numbers['lost newest']:.0%}",
        "damage of retold vs other memories":
            f"{numbers['damage retold']:.2f} / {numbers['damage other']:.2f}",
        "hard memories: mean chain length / chains longer than 1 link":
            f"{numbers['hops']:.2f} / {numbers['far']:.1f}",
        "stories told more than once with mixed labels":
            f"{numbers['mixed stories']:.1f} of {numbers['stories']:.0f}",
    }


if __name__ == "__main__":
    g = add_importance(load_graph())
    sim = Simulator(g)

    # the healthy graph as a run without damage, where every link works and nothing is erased
    healthy = SimpleNamespace(
        labels={node: "accessible" for node in g},
        damage={node: 0.0 for node in g},
        strength=sim.weights,
        broken=set(),
        hops={},
        erase_threshold=float("inf"),
    )
    columns = {"healthy": column(describe(g, healthy), sim.cue_threshold)}

    # the mean of the runs of each severity
    for severity in SEVERITY:
        runs = pd.DataFrame([describe(g, sim.run(severity, seed)) for seed in range(RUNS)])
        columns[severity] = column(runs.mean(), sim.cue_threshold, runs)

    print(f"Calvin, {len(g)} memories, {g.number_of_edges()} links, mean over {RUNS} runs per "
          "severity\n")
    print(pd.DataFrame(columns).to_markdown())