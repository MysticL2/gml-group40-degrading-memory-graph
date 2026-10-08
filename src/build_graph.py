"""Turn one speaker's facts into a memory graph with three link types.

Two memories are linked when they are (a link can have more than one type):
  conversation  from the same session, at most CONV_WINDOW lines apart
  entity        about the same name or place (the two speakers' own names don't count)
  topic         similar in meaning: each memory is linked to its most similar memory,
                plus up to TOPIC_K - 1 more if they score at least TOPIC_MIN

All settings are plain constants so the group can change them and re-run.
"""
import re
from collections import Counter
from itertools import combinations

import networkx as nx
import numpy as np
from sentence_transformers import SentenceTransformer

from load_locomo import first_line

CONV_WINDOW = 3
TOPIC_MODEL = "all-MiniLM-L6-v2"
TOPIC_K = 3
TOPIC_MIN = 0.5  # lowest similarity that still counts as a link
ENTITY_MAX_SHARE = 0.25  # ignore a name that appears in more than this share of the facts

EDGE_TYPES = ["conversation", "entity", "topic"]
NOT_NAMES = {"The", "She", "Her", "His", "They", "Their", "This", "That", "After", "When"}

model = None  # the embedding model, loaded the first time it is needed


def add_link(g, a, b, kind, weight=1.0):
    """Add a link between memories a and b, or add a type to a link that already exists."""
    if g.has_edge(a, b):
        g[a][b]["types"][kind] = weight
    else:
        g.add_edge(a, b, types={kind: weight})


def names_in(text, exclude):
    """Capitalised words in a fact (except the first word), as a rough guess at names and places."""
    found = set()
    for word in text.split()[1:]:  # the first word is capitalised anyway
        word = word.strip(".,;:!?'\"()").replace("'s", "")
        if re.fullmatch(r"[A-Z][a-z]{2,}", word) and word not in exclude and word not in NOT_NAMES:
            found.add(word)
    return found


def similarity(texts):
    """Return a matrix with the similarity (about 0 to 1) between every pair of texts."""
    global model
    if model is None:
        model = SentenceTransformer(TOPIC_MODEL)
    vectors = model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
    return vectors @ vectors.T


def build(speaker):
    facts = speaker["facts"]
    g = nx.Graph(conv=speaker["conv"], speaker=speaker["speaker"])
    for f in facts:
        g.add_node(f["id"], text=f["text"], session=f["session"], turns=f["turns"])

    # conversation: same session, close in the conversation
    for a, b in combinations(facts, 2):
        if a["session"] == b["session"] and abs(first_line(a) - first_line(b)) <= CONV_WINDOW:
            add_link(g, a["id"], b["id"], "conversation")

    # entity: share a name or place that is not too common
    exclude = {speaker["speaker"], speaker["other"]}
    names = [names_in(f["text"], exclude) for f in facts]
    counts = Counter(name for found in names for name in found)
    too_common = {name for name, c in counts.items() if c > ENTITY_MAX_SHARE * len(facts)}
    for a, b in combinations(range(len(facts)), 2):
        shared = (names[a] & names[b]) - too_common
        if shared:
            add_link(g, facts[a]["id"], facts[b]["id"], "entity", float(len(shared)))

    # topic: similar meaning (the speakers' names are removed first, so they don't count as similarity)
    speaker_names = f"{speaker['speaker']}|{speaker['other']}".lower()
    texts = [re.sub(speaker_names, " ", f["text"].lower()).strip() for f in facts]
    sim = similarity(texts)
    np.fill_diagonal(sim, 0)  # a memory is not similar to itself
    for a in range(len(facts)):
        closest = np.argsort(-sim[a])[:TOPIC_K]
        for rank, b in enumerate(closest):
            if rank == 0 or sim[a, b] >= TOPIC_MIN:  # always keep the most similar one
                add_link(g, facts[a]["id"], facts[b]["id"], "topic", round(float(sim[a, b]), 3))
    return g


def attempts(speaker):
    """Match each dataset question to the memories it points to (by their "D1:3" pointers)."""
    memories_at = {}  # pointer -> ids of the memories with that pointer
    for f in speaker["facts"]:
        for t in f["turns"]:
            memories_at.setdefault(t, []).append(f["id"])

    out = []
    for q in speaker["questions"]:
        targets = set()
        for t in q["turns"]:
            targets.update(memories_at.get(t, []))
        if targets:
            out.append({"question": q["question"], "category": q["category"], "targets": sorted(targets)})
    return out


if __name__ == "__main__":
    from load_locomo import find_person

    person = find_person("Caroline")
    g = build(person)
    print(person["speaker"], ":", g.number_of_nodes(), "memories,", g.number_of_edges(), "links")
    for kind in EDGE_TYPES:
        print(" ", kind, sum(1 for _, _, d in g.edges(data=True) if kind in d["types"]))
    print("Questions that point to a memory:", len(attempts(person)))