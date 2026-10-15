"""Find the memories a speaker keeps coming back to: the same memory told again in different sessions.

Two memories are a repeat when their topic similarity is at least REPEAT_MIN and they come from
different sessions (facts from one session are often one remark split up, not a retelling).
Repeats are grouped (connected pieces), and a group is important when it spans at least
MIN_SESSIONS sessions. Changes nothing in the graph.

Run from the main folder:
    python analysis/repeated_memories.py                 (Calvin)
    python analysis/repeated_memories.py Melanie
    python analysis/repeated_memories.py John conv-41
Saves outputs/important_memories/<conv>_<speaker>_repeats.json and outputs/figures/<conv>_<speaker>_repeats.png
"""
import json
import os
import sys

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from build_graph import build, cosines
from load_locomo import find_person
from one_person import LABEL_COLORS, ROUTE_TYPES, finish, load_labels

REPEAT_MIN = 0.7  # at 0.65 most music memories fall into one big group; at 0.7 the groups are single events
MIN_SESSIONS = 3  # a group told in at least this many sessions is important


def repeat_groups(person):
    """Return the groups of repeated memories, most sessions first, and the repeat pairs."""
    facts = person["facts"]
    sim = cosines(person)
    repeats = nx.Graph()
    for a in range(len(facts)):
        for b in range(a + 1, len(facts)):
            if sim[a, b] >= REPEAT_MIN and facts[a]["session"] != facts[b]["session"]:
                repeats.add_edge(a, b, similarity=round(float(sim[a, b]), 3))

    groups = []
    for members in nx.connected_components(repeats):
        members = sorted(members)
        sessions = sorted({facts[i]["session"] for i in members})
        # the memory most similar to the rest of its group stands for the group
        centre = max(members, key=lambda i: np.mean([sim[i, j] for j in members if j != i]))
        groups.append({"members": members, "sessions": sessions, "centre": centre})
    groups.sort(key=lambda grp: (-len(grp["sessions"]), -len(grp["members"])))
    return groups, repeats


def save(person, groups, repeats, labels, path):
    facts = person["facts"]
    out = {
        "conv": person["conv"],
        "speaker": person["speaker"],
        "settings": {"repeat_min": REPEAT_MIN, "min_sessions": MIN_SESSIONS},
        "groups": [],
    }
    for n, grp in enumerate(groups):
        out["groups"].append({
            "group": n,
            "important": len(grp["sessions"]) >= MIN_SESSIONS,
            "sessions": grp["sessions"],
            "summary": facts[grp["centre"]]["text"],
            "memories": [{
                "id": i,
                "session": facts[i]["session"],
                "route_type": labels.get(i, [None])[0],
                "text": facts[i]["text"],
                "repeats": [{"id": j, "similarity": repeats[i][j]["similarity"]} for j in sorted(repeats[i])],
            } for i in grp["members"]],
        })
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1, ensure_ascii=False)
    print("Saved", path)


def draw(g, pos, groups, repeats, labels, path):
    """The memory graph with the important memories drawn large, outlined and numbered."""
    important = {i for grp in groups if len(grp["sessions"]) >= MIN_SESSIONS for i in grp["members"]}
    repeated = {i for grp in groups for i in grp["members"]} - important

    plt.figure(figsize=(10, 8))
    nx.draw_networkx_edges(g, pos, edge_color="#DDDDDD", width=0.6)
    nx.draw_networkx_edges(g, pos, edgelist=[(a, b) for a, b in repeats.edges if a in important],
                           edge_color="black", width=1.8, style="dashed")
    for t in ROUTE_TYPES:
        colour = LABEL_COLORS[t]
        kind = [i for i in g if labels.get(i, ["verbal"])[0] == t]
        nx.draw_networkx_nodes(g, pos, nodelist=[i for i in kind if i not in important | repeated],
                               node_size=25, node_color=colour, alpha=0.5, label=t)
        nx.draw_networkx_nodes(g, pos, nodelist=[i for i in kind if i in repeated],
                               node_size=70, node_color=colour, edgecolors="#555555", linewidths=0.8)
        nx.draw_networkx_nodes(g, pos, nodelist=[i for i in kind if i in important],
                               node_size=260, node_color=colour, edgecolors="black", linewidths=2)
    nx.draw_networkx_labels(g, pos, labels={i: str(i) for i in important}, font_size=7, font_weight="bold")

    handles, names = plt.gca().get_legend_handles_labels()
    handles += [plt.Line2D([], [], marker="o", ls="", ms=12, mfc="white", mec="black", mew=2),
                plt.Line2D([], [], marker="o", ls="", ms=7, mfc="white", mec="#555555"),
                plt.Line2D([], [], color="black", ls="--", lw=1.8)]
    names += [f"important: told in {MIN_SESSIONS}+ sessions ({len(important)})",
              f"repeated in 2 sessions ({len(repeated)})", "repeat of the same memory"]
    plt.legend(handles, names, title="route label / importance", loc="upper left", frameon=False, fontsize=8)
    plt.title(f"Repeated memories: {g.graph['speaker']}, similarity {REPEAT_MIN}+ across sessions")
    finish(path)


if __name__ == "__main__":
    name = sys.argv[1] if len(sys.argv) > 1 else "Calvin"
    conv = sys.argv[2] if len(sys.argv) > 2 else None
    person = find_person(name, conv)
    labels = load_labels(person)

    groups, repeats = repeat_groups(person)
    for grp in groups:
        if len(grp["sessions"]) >= MIN_SESSIONS:
            print(f"{len(grp['sessions'])} sessions, memories {grp['members']}: {person['facts'][grp['centre']]['text']}")

    name = f"{person['conv']}_{person['speaker']}"
    os.makedirs(os.path.join("outputs", "important_memories"), exist_ok=True)
    save(person, groups, repeats, labels, os.path.join("outputs", "important_memories", name + "_repeats.json"))

    g = build(person)
    pos = nx.spring_layout(g, seed=0, k=0.35)  # the same layout as one_person.py, so the pictures match
    draw(g, pos, groups, repeats, labels, os.path.join("outputs", "figures", name + "_repeats.png"))
