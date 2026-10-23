"""The damage simulator: takes a healthy memory graph and returns one damaged version of it (version 0).

The result is the hidden answer key. A model never sees it as input: it only sees the healthy graph and
the answer logs of the revealed memories. One healthy graph + many seeds = many simulated patients.

Works on any networkx graph whose memories (nodes) have:
    session   when it was said (1, 2, ...); later = newer
    turn      optional, tie-breaker within a session (else the first line in `turns`, else 0)
    group     optional, retold group (see retold.py): tellings of one memory are damaged together
              and the memory is as old as its first telling

One run, with every setting in DEFAULTS:
    1  seeds      the newest SEED_FRAC of memories (or random ones, seeds_by="random")
    2  seed hit   each seed is erased with p_erase, otherwise weak
    3  spread     each other memory linked to a seed becomes weak with p_spread (one draw per memory)
    4  links      a link breaks if it touches an erased memory; a link touching a weak memory breaks
                  with p_break; a link between two strong memories survives
    5  labels     strong = accessible, erased = lost; weak = hard to reach if a chain of surviving links
                  still reaches an accessible memory, otherwise lost (cut off)
    6  answers    every memory is asked `tries` times, each answered with p_answer[label];
                  only a random reveal_frac of memories show their count to the model

Run it to see what the settings do to Calvin's graph (label mix, cut-offs, hop distances):
    python src/simulate.py
    python src/simulate.py --random      (random-damage control)
"""
import sys
from collections import Counter

import networkx as nx
import numpy as np

LABELS = ["accessible", "hard", "lost"]  # y = 0, 1, 2

# Picked on Calvin (50 seeds) so that hard to reach is the smallest class while as many hard-to-reach
# memories as possible still sit 2+ steps from an accessible one. With 0.5 / 0.5 / 0.5, hard to reach
# was the largest class. The trade-off table is in CLAUDE.md, section 6.1.
DEFAULTS = {
    "seeds_by": "age",  # "age" (newest first) or "random" (the control)
    "seed_frac": 1 / 3,
    "p_erase": 0.7,
    "p_spread": 0.5,
    "p_break": 0.7,
    "tries": 5,
    "p_answer": {"accessible": 0.9, "hard": 0.4, "lost": 0.05},
    "reveal_frac": 0.2,
}


def age_key(g, i):
    """Sort key for the age of one memory: (session, turn). Larger = newer."""
    node = g.nodes[i]
    if node.get("turn") is not None:
        turn = node["turn"]
    elif node.get("turns"):
        turn = min(line for _, line in node["turns"])
    else:
        turn = 0
    return (node["session"], turn)


def units(g):
    """Group the memories into units that share one fate: a retold group, or a single memory.
    Returns {unit: sorted members}, units in a fixed order."""
    out = {}
    for i in sorted(g):
        group = g.nodes[i].get("group")
        out.setdefault(("group", group) if group is not None else ("memory", i), []).append(i)
    return out


def surviving_graph(g, state, edge_y):
    """The damaged map: the memories that are not erased and the links that still work. Tellings of one
    retold story are the same memory, so reaching one reaches all of them (a free step, weight 0)."""
    alive = nx.Graph()
    alive.add_nodes_from(i for i in g if state[i] != "erased")
    alive.add_edges_from(((a, b) for (a, b), ok in edge_y.items() if ok), weight=1)
    for members in units(g).values():
        kept = [i for i in members if state[i] != "erased"]
        alive.add_edges_from(((kept[0], j) for j in kept[1:]), weight=0)
    return alive


def cue_path(g, run, memory):
    """For a hard-to-reach memory: the shortest chain of working links from it to an accessible memory,
    as a list of memories [memory, ..., accessible one]. None for any other memory."""
    if run["y"][memory] != 1:
        return None
    alive = surviving_graph(g, run["state"], run["edge_y"])
    accessible = [i for i in g if run["y"][i] == 0]
    dist, paths = nx.single_source_dijkstra(alive, memory)
    best = min((i for i in accessible if i in dist), key=lambda i: (dist[i], i))
    return paths[best]


def simulate(g, seed, **settings):
    """One damaged version of g. Same g, seed and settings = the same run, always.

    Returns a dict:
        seed, settings
        y          {memory: 0 accessible, 1 hard to reach, 2 lost}
        state      {memory: strong / weak / erased}
        cause      {memory: none / seed / spread / cut_off}  (cut_off = weak, but no chain reaches it)
        hops       {hard-to-reach memory: steps to the nearest accessible memory, surviving links only}
        edge_y     {(a, b) with a < b: 1 still works, 0 broken}
        answers    {memory: correct answers out of `tries`} (every memory; the model may only see revealed ones)
        revealed   {memory: True if the model sees its answers}
    """
    cfg = {**DEFAULTS, **settings}
    unknown = set(settings) - set(DEFAULTS)
    if unknown:
        raise ValueError(f"unknown settings: {sorted(unknown)}")
    rng = np.random.default_rng(seed)
    n = g.number_of_nodes()
    groups = units(g)
    unit_of = {i: u for u, members in groups.items() for i in members}

    # 1  seeds: whole units, newest first (a retold memory is as old as its first telling)
    order = list(groups)
    if cfg["seeds_by"] == "age":
        order.sort(key=lambda u: min(age_key(g, i) for i in groups[u]), reverse=True)
    elif cfg["seeds_by"] == "random":
        order = [order[k] for k in rng.permutation(len(order))]
    else:
        raise ValueError(f"seeds_by must be 'age' or 'random', not {cfg['seeds_by']!r}")
    seeds, covered = [], 0
    for u in order:
        if covered >= round(cfg["seed_frac"] * n):
            break
        seeds.append(u)
        covered += len(groups[u])
    seeds = sorted(seeds, key=str)

    # 2  seed hit: one draw per unit, so every telling of a memory gets the same fate
    unit_state = {u: "strong" for u in groups}
    for u in seeds:
        unit_state[u] = "erased" if rng.random() < cfg["p_erase"] else "weak"

    # 3  spread, one step: a unit next to any seed becomes weak with p_spread
    seed_members = {i for u in seeds for i in groups[u]}
    exposed = sorted({unit_of[j] for i in seed_members for j in g[i] if unit_of[j] not in seeds}, key=str)
    spread = set()
    for u in exposed:
        if rng.random() < cfg["p_spread"]:
            unit_state[u] = "weak"
            spread.add(u)

    state = {i: unit_state[unit_of[i]] for i in g}

    # 4  links
    edge_y = {}
    for a, b in sorted(tuple(sorted(e)) for e in g.edges()):
        ends = (state[a], state[b])
        if "erased" in ends:
            edge_y[(a, b)] = 0
        elif "weak" in ends:
            edge_y[(a, b)] = 0 if rng.random() < cfg["p_break"] else 1
        else:
            edge_y[(a, b)] = 1

    # 5  labels by reachability on the surviving graph
    alive = surviving_graph(g, state, edge_y)
    accessible = {i for i in g if state[i] == "strong"}
    dist = nx.multi_source_dijkstra_path_length(alive, accessible) if accessible else {}

    y, cause, hops = {}, {}, {}
    for i in sorted(g):
        u = unit_of[i]
        cause[i] = "seed" if u in seeds else "spread" if u in spread else "none"
        if state[i] == "strong":
            y[i] = 0
        elif state[i] == "erased":
            y[i] = 2
        elif i in dist:
            y[i] = 1
            hops[i] = dist[i]
        else:
            y[i] = 2
            cause[i] = "cut_off"

    # 6  answer logs and the revealed memories
    answers = {i: int(rng.binomial(cfg["tries"], cfg["p_answer"][LABELS[y[i]]])) for i in sorted(g)}
    shown = set(rng.choice(sorted(g), size=round(cfg["reveal_frac"] * n), replace=False).tolist())
    revealed = {i: i in shown for i in sorted(g)}

    return {"seed": seed, "settings": cfg, "y": y, "state": state, "cause": cause, "hops": hops,
            "edge_y": edge_y, "answers": answers, "revealed": revealed}


def split_seeds(n_runs, fractions=(0.6, 0.2, 0.2), first=0):
    """Split simulator seeds into train / val / test runs. Every memory of a test run is a test example,
    and no test run is seen in training: the model is tested on new simulated patients."""
    seeds = list(range(first, first + n_runs))
    n_train = round(fractions[0] * n_runs)
    n_val = round(fractions[1] * n_runs)
    return {"train": seeds[:n_train], "val": seeds[n_train:n_train + n_val], "test": seeds[n_train + n_val:]}


def summary(runs):
    """Print the label mix, cut-offs and hop distances over a list of runs (the step 0 checks)."""
    counts, hops, cut = Counter(), Counter(), 0
    for r in runs:
        counts.update(LABELS[v] for v in r["y"].values())
        hops.update(min(h, 3) for h in r["hops"].values())
        cut += sum(c == "cut_off" for c in r["cause"].values())
    total, h = sum(counts.values()), sum(hops.values()) or 1
    print(f"{len(runs)} runs, per run on average:")
    for lab in LABELS:
        print(f"  {lab:<11}{counts[lab] / len(runs):6.1f}  ({counts[lab] / total:.0%})")
    print(f"  weak but cut off (lost): {cut / len(runs):.1f}")
    print("  hard to reach, steps to the nearest accessible memory: "
          + ", ".join(f"{'3+' if k == 3 else k}: {hops[k] / h:.0%}" for k in sorted(hops)))
    mixes = [Counter(r["y"].values()) for r in runs]
    print("  smallest hard-to-reach count in one run:", min(m[1] for m in mixes))


if __name__ == "__main__":
    from load_graph import load_graph
    from retold import add_retold

    g = add_retold(load_graph())
    told = sum(1 for i in g if g.nodes[i]["group"] is not None)
    print(f"{g.graph['speaker']}: {g.number_of_nodes()} memories, {g.number_of_edges()} links, "
          f"{told} memories in {len(units(g)) - (g.number_of_nodes() - told)} retold groups")
    settings = {"seeds_by": "random"} if "--random" in sys.argv else {}
    summary([simulate(g, s, **settings) for s in range(50)])
