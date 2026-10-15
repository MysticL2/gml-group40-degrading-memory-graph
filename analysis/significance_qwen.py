"""Ask a local LLM (Ollama) how significant each memory is, then compare its answers with the
memories the speaker retells across sessions (repeated_memories.py).

Importance has two sources. Rehearsal (a memory told again and again) is found by
repeated_memories.py. Significance (what happened matters, even if told once) is judged here:
high points, low points and turning points of a life story [McAdams, 2001], such as an accident.
Each memory gets a score from 1 to 5. The LLM sees one memory at a time and nothing else, so it
cannot count repeats and the two sources stay separate.
Changes nothing in the graph or the route labels.

Run from the main folder (Ollama must be running, with the model pulled: ollama pull qwen3:8b):
    python analysis/significance_qwen.py                 (Calvin)
    python analysis/significance_qwen.py Melanie
    python analysis/significance_qwen.py John conv-41
Saves outputs/significance_qwen3/<conv>_<speaker>.json and outputs/figures/<conv>_<speaker>_significance.png.
Memories already in the json are skipped, so you can stop and restart.
"""
import json
import os
import statistics
import sys
import urllib.error
import urllib.request

import matplotlib.pyplot as plt
import networkx as nx

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.dirname(__file__))
from build_graph import build
from load_locomo import find_person
from one_person import finish
from repeated_memories import MIN_SESSIONS, repeat_groups

MODEL = "qwen3:8b"  # the model used for the route labels
URL = "http://localhost:11434"
SIGNIFICANT_MIN = 4  # a score of at least this counts as significant

PROMPT = """You judge how significant one event in {name}'s life is: whether it would stand out
when {name} tells their life story.

Significant events are:
- high points: a big success, a dream coming true, a peak experience,
- low points: an accident, illness, loss, failure, conflict or scare,
- turning points: a move, a new job or relationship, a breakup, a decision that changes their path.
A significant event is significant even if it happened only once.

Not significant: routine activities, general habits, opinions, values, plans for later, small
practical steps (for example dealing with paperwork), however positive or emotional the wording.

Score the memory:
5 = a major high point, low point or turning point
4 = a clearly significant event
3 = a notable event, but not life-shaping
2 = a minor event or an ongoing habit
1 = no event: a fact, opinion, value or routine detail

The memory: "{text}"

Answer with JSON only: {{"score": <1-5>, "reason": "<one short sentence>"}}"""


def check_ollama():
    """Stop with a clear message if Ollama is not running or the model is missing."""
    try:
        with urllib.request.urlopen(URL + "/api/tags", timeout=5) as response:
            models = [m["name"] for m in json.loads(response.read())["models"]]
    except urllib.error.URLError:
        sys.exit("Ollama is not running. Open the Ollama app, or run: ollama serve")
    if MODEL not in models:
        sys.exit(f"Model {MODEL} missing. Run: ollama pull {MODEL}")


def ask_score(person, fact):
    """Ask Ollama for the score of one memory. Returns {"score", "reason"}; score 0 if the answer is unusable."""
    body = {
        "model": MODEL,
        "prompt": PROMPT.format(name=person["speaker"], text=fact["text"]),
        "stream": False,
        "think": False,  # no "thinking out loud" (for models like qwen3)
        "format": "json",
        "options": {"temperature": 0},  # same answer every time
    }
    request = urllib.request.Request(URL + "/api/generate", json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(request) as response:
        reply = json.loads(response.read())["response"]
    try:
        answer = json.loads(reply)
        score = int(answer["score"])
        return {"score": score if 1 <= score <= 5 else 0, "reason": str(answer.get("reason", ""))}
    except Exception:
        return {"score": 0, "reason": "unusable answer: " + reply[:200]}


def compare(person, scores, groups):
    """Print how the LLM scores line up with the memories retold across sessions."""
    retold = {i for grp in groups if len(grp["sessions"]) >= MIN_SESSIONS for i in grp["members"]}
    valid = {i: s["score"] for i, s in scores.items() if s["score"] > 0}
    picked = {i for i, s in valid.items() if s >= SIGNIFICANT_MIN}

    print(f"\nScores: " + ", ".join(f"{k}: {sum(1 for s in valid.values() if s == k)}" for k in range(1, 6)))
    unusable = len(scores) - len(valid)
    if unusable:
        print(f"Unusable answers (score 0): {unusable}. Delete them from the json and run again to retry.")
    in_retold = [valid[i] for i in retold if i in valid]
    others = [s for i, s in valid.items() if i not in retold]
    if in_retold and others:
        print(f"Average score: retold memories {statistics.mean(in_retold):.2f}, other memories {statistics.mean(others):.2f}")
    print(f"Retold memories the LLM also calls significant (score {SIGNIFICANT_MIN}+): {len(retold & picked)} of {len(retold)}")
    print(f"Memories the LLM calls significant: {len(picked)}, of which retold: {len(retold & picked)}")
    print(f"Important by either source (retold or significant): {len(retold | picked)}")

    print("\nScore 5:")
    for i in sorted(i for i, s in valid.items() if s == 5):
        print(f"  {i}{' (retold)' if i in retold else ''}: {person['facts'][i]['text']}")
    return retold


def draw(g, pos, scores, retold, path):
    """The memory graph with each memory sized and coloured by its LLM score; retold memories outlined."""
    plt.figure(figsize=(10, 8))
    nx.draw_networkx_edges(g, pos, edge_color="#DDDDDD", width=0.6)
    nodes = list(g)
    values = [scores.get(i, {"score": 0})["score"] for i in nodes]
    dots = nx.draw_networkx_nodes(g, pos, nodelist=nodes, node_color=values, cmap="YlOrRd", vmin=1, vmax=5,
                                  node_size=[15 + 50 * (v - 1) ** 1.5 if v else 10 for v in values],
                                  edgecolors=["black" if i in retold else "none" for i in nodes],
                                  linewidths=[2 if i in retold else 0 for i in nodes])
    plt.colorbar(dots, label="LLM significance score (1 no event, 5 high point, low point or turning point)", shrink=0.7)
    nx.draw_networkx_labels(g, pos, labels={i: str(i) for i in nodes if scores.get(i, {"score": 0})["score"] >= SIGNIFICANT_MIN},
                            font_size=6, font_weight="bold")
    outline = plt.Line2D([], [], marker="o", ls="", ms=10, mfc="white", mec="black", mew=2)
    plt.legend([outline], [f"retold in {MIN_SESSIONS}+ sessions ({len(retold)})"], loc="upper left", frameon=False)
    plt.title(f"Significance by {MODEL}: {g.graph['speaker']} (numbered: score {SIGNIFICANT_MIN}+)")
    finish(path)


if __name__ == "__main__":
    name = sys.argv[1] if len(sys.argv) > 1 else "Calvin"
    conv = sys.argv[2] if len(sys.argv) > 2 else None
    person = find_person(name, conv)
    check_ollama()

    os.makedirs(os.path.join("outputs", "significance_qwen3"), exist_ok=True)
    path = os.path.join("outputs", "significance_qwen3", f"{person['conv']}_{person['speaker']}.json")
    scores = {}
    if os.path.exists(path):  # continue where a previous run stopped
        with open(path) as f:
            scores = {int(i): s for i, s in json.load(f).items()}

    for fact in person["facts"]:
        if fact["id"] not in scores:
            scores[fact["id"]] = ask_score(person, fact)
            with open(path, "w", encoding="utf-8") as f:  # save after every memory
                json.dump({str(i): scores[i] for i in sorted(scores)}, f, indent=1, ensure_ascii=False)
        s = scores[fact["id"]]
        print(f"{fact['id']} [{s['score']}] {fact['text']}\n      -> {s['reason']}")
    print("Saved", path, "using model", MODEL)

    groups, _ = repeat_groups(person)
    retold = compare(person, scores, groups)

    g = build(person)
    pos = nx.spring_layout(g, seed=0, k=0.35)  # the same layout as one_person.py, so the pictures match
    draw(g, pos, scores, retold, os.path.join("outputs", "figures", f"{person['conv']}_{person['speaker']}_significance.png"))
