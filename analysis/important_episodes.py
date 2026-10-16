"""Turn the reviewed important memories of one speaker into episodes: one event or theme, however
many facts tell it. Changes nothing in the graph.

Input: outputs/important_memories/<conv>_<speaker>_review.csv, reviewed by hand:
  keep             yes / no: is the memory important
  same_episode_as  optional id of another memory about the same event, to put the two together
The first run makes this file, with every memory that is retold or significant, and stops so you
can fill in keep. Later runs read it and never overwrite it, so the review is safe.

Memories retold across sessions (repeated_memories.py) form one episode per group. Every other
kept memory is its own episode, unless same_episode_as joins it to another one. Similarity alone
cannot do this: a concert on the Frank Ocean tour and a separate Boston show score about the same.

Each episode has one central memory (the most similar to the rest of its episode); the others are
retellings. An episode is important because it is retold (3+ sessions), significant (LLM score 4+),
or both.

Run from the main folder, after repeated_memories.py and significance_qwen.py:
    python analysis/important_episodes.py                 (Calvin)
    python analysis/important_episodes.py John conv-41
Saves outputs/important_memories/<conv>_<speaker>_episodes.json and
outputs/figures/<conv>_<speaker>_episodes.png
"""
import csv
import json
import os
import sys

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.dirname(__file__))
from build_graph import build, cosines
from load_locomo import find_person
from one_person import finish, load_labels
from repeated_memories import MIN_SESSIONS
from significance_qwen import SIGNIFICANT_MIN

COLOURS = plt.get_cmap("tab20").colors
REVIEW_COLUMNS = ["id", "keep", "same_episode_as", "found_by", "session", "route_type", "text", "retold",
                  "retold_group", "retold_sessions", "qwen_score", "qwen_reason"]


def make_review(person, groups_path, scores_path, path):
    """Write the csv to review by hand: every memory that is retold or significant, keep left empty."""
    for needed, script in ((groups_path, "repeated_memories.py"), (scores_path, "significance_qwen.py")):
        if not os.path.exists(needed):
            sys.exit(f"{needed} missing. Run: python analysis/{script} {person['speaker']} {person['conv']}")
    with open(groups_path, encoding="utf-8") as f:
        groups = [g for g in json.load(f)["groups"] if len(g["sessions"]) >= MIN_SESSIONS]
    with open(scores_path, encoding="utf-8") as f:
        scores = {int(i): s for i, s in json.load(f).items()}
    retold = {m["id"]: g for g in groups for m in g["memories"]}
    labels = load_labels(person)

    rows = []
    for fact in person["facts"]:
        i = fact["id"]
        significant = scores[i]["score"] >= SIGNIFICANT_MIN
        if i not in retold and not significant:
            continue
        g = retold.get(i)
        rows.append({
            "id": i, "keep": "", "same_episode_as": "",
            "found_by": "both" if g and significant else "retold only" if g else "qwen only",
            "session": fact["session"], "route_type": labels.get(i, [""])[0], "text": fact["text"],
            "retold": "yes" if g else "no", "retold_group": g["group"] if g else "",
            "retold_sessions": " ".join(map(str, g["sessions"])) if g else "",
            "qwen_score": scores[i]["score"], "qwen_reason": scores[i]["reason"],
        })
    order = {"both": 0, "retold only": 1, "qwen only": 2}
    rows.sort(key=lambda r: (order[r["found_by"]], -r["qwen_score"], r["id"]))
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=REVIEW_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)


def read_review(path):
    """Return {id: row} for the kept memories of the reviewed csv."""
    with open(path, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    missing = [r["id"] for r in rows if r["keep"].strip().lower() not in ("yes", "no")]
    if missing:
        sys.exit(f"{path}: keep must be yes or no. Not filled in yet for memories {', '.join(missing)}")
    return {int(r["id"]): r for r in rows if r["keep"].strip().lower() == "yes"}


def episodes(person, kept, groups_path):
    """Group the kept memories into episodes. Returns a list of {members, central, why}."""
    with open(groups_path, encoding="utf-8") as f:
        groups = [g for g in json.load(f)["groups"] if len(g["sessions"]) >= MIN_SESSIONS]

    together = nx.Graph()
    together.add_nodes_from(kept)
    for g in groups:  # a retold group is one episode
        members = [m["id"] for m in g["memories"] if m["id"] in kept]
        dropped = [m["id"] for m in g["memories"] if m["id"] not in kept]
        if members and dropped:  # retellings of one memory should decay alike, so keep all or none
            print(f"Warning: retold group {g['group']} is only partly kept; keep = no for {dropped}")
        together.add_edges_from(zip(members, members[1:]))
    for i, row in kept.items():  # joined by hand
        other = row.get("same_episode_as", "").strip()
        if other:
            if int(other) not in kept:
                sys.exit(f"Memory {i}: same_episode_as {other} is not a kept memory")
            together.add_edge(i, int(other))

    sim = cosines(person)
    out = []
    for members in nx.connected_components(together):
        members = sorted(members)
        central = max(members, key=lambda i: np.mean([sim[i, j] for j in members if j != i] or [0]))
        retold = any(kept[i]["retold"] == "yes" for i in members)
        significant = any(int(kept[i]["qwen_score"]) >= SIGNIFICANT_MIN for i in members)
        out.append({"members": members, "central": central,
                    "why": "both" if retold and significant else "retold" if retold else "significant"})
    out.sort(key=lambda e: (-len(e["members"]), e["central"]))
    return out


def save(person, eps, kept, path):
    facts = person["facts"]
    data = {"conv": person["conv"], "speaker": person["speaker"], "episodes": [], "nodes": {}}
    for n, e in enumerate(eps):
        data["episodes"].append({
            "episode": n,
            "why": e["why"],
            "summary": facts[e["central"]]["text"],
            "sessions": sorted({facts[i]["session"] for i in e["members"]}),
            "memories": [{"id": i, "role": "central" if i == e["central"] else "retelling",
                          "session": facts[i]["session"], "route_type": kept[i]["route_type"],
                          "qwen_score": int(kept[i]["qwen_score"]), "retold": kept[i]["retold"] == "yes",
                          "text": facts[i]["text"]} for i in e["members"]],
        })
        for i in e["members"]:  # per memory, to join with the graph by id
            data["nodes"][str(i)] = {"episode": n, "role": "central" if i == e["central"] else "retelling"}
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=1, ensure_ascii=False)
    print("Saved", path)


def draw(g, pos, eps, path):
    """The memory graph: one colour per episode, its central memory large and numbered."""
    plt.figure(figsize=(11, 8))
    nx.draw_networkx_edges(g, pos, edge_color="#E2E2E2", width=0.6)
    inside = {i for e in eps for i in e["members"]}
    nx.draw_networkx_nodes(g, pos, nodelist=[i for i in g if i not in inside], node_size=12, node_color="#BBBBBB")
    for n, e in enumerate(eps):
        colour = COLOURS[n % len(COLOURS)]
        others = [i for i in e["members"] if i != e["central"]]
        nx.draw_networkx_edges(g, pos, edgelist=[(e["central"], i) for i in others], edge_color=[colour],
                               width=1.5, style="dashed")
        nx.draw_networkx_nodes(g, pos, nodelist=others, node_size=70, node_color=[colour], edgecolors="#444444",
                               linewidths=0.6)
        summary = g.nodes[e["central"]]["text"].replace(g.graph["speaker"] + " ", "", 1)
        nx.draw_networkx_nodes(g, pos, nodelist=[e["central"]], node_size=300, node_color=[colour],
                               edgecolors="black", linewidths=2,
                               label=f"{e['central']} ({e['why']}, {len(e['members'])}): {summary[:55]}")
    nx.draw_networkx_labels(g, pos, labels={e["central"]: str(e["central"]) for e in eps}, font_size=7,
                            font_weight="bold")
    plt.legend(title="episode: central memory (why, memories)", loc="upper left", bbox_to_anchor=(1.0, 1.0),
               frameon=False, fontsize=7, title_fontsize=8, markerscale=0.6)
    plt.title(f"Important episodes: {g.graph['speaker']}, {len(eps)} episodes from {len(inside)} memories")
    finish(path)


if __name__ == "__main__":
    name = sys.argv[1] if len(sys.argv) > 1 else "Calvin"
    conv = sys.argv[2] if len(sys.argv) > 2 else None
    person = find_person(name, conv)
    base = os.path.join("outputs", "important_memories", f"{person['conv']}_{person['speaker']}")

    review = base + "_review.csv"
    if not os.path.exists(review):
        scores = os.path.join("outputs", "significance_qwen3", f"{person['conv']}_{person['speaker']}.json")
        make_review(person, base + "_repeats.json", scores, review)
        sys.exit(f"Made {review}. Fill in keep (yes / no) and, if needed, same_episode_as, then run again.")

    kept = read_review(review)
    eps = episodes(person, kept, base + "_repeats.json")
    for e in eps:
        print(f"[{e['why']}] {e['central']} + {[i for i in e['members'] if i != e['central']]}: "
              f"{person['facts'][e['central']]['text']}")
    save(person, eps, kept, base + "_episodes.json")

    g = build(person)
    pos = nx.spring_layout(g, seed=0, k=0.35)  # the same layout as one_person.py, so the pictures match
    draw(g, pos, eps, os.path.join("outputs", "figures", f"{person['conv']}_{person['speaker']}_episodes.png"))
