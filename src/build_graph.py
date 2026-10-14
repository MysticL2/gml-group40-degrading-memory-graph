"""Turn one speaker's facts into a memory graph with three link types.

Two memories are linked when they are (a link can have more than one type, and keeps all of them):
  conversation  from the same session, at most CONV_WINDOW lines apart
  term          about the same named entity, or sharing 2 terms, or sharing 1 concept and
                similar in meaning (see terms.py)
  topic         similar in meaning: each memory is linked to its TOPIC_K most similar
                memories, if they score at least TOPIC_MIN

All settings are in config.py so the group can change them and re-run.
"""
import re
from itertools import combinations

import networkx as nx
import numpy as np
from sentence_transformers import SentenceTransformer

from config import CONV_WINDOW, TOPIC_K, TOPIC_MIN, TOPIC_MODEL
from load_locomo import first_line
from terms import extract, term_links

EDGE_TYPES = ["conversation", "term", "topic"]

model = None  # the embedding model, loaded the first time it is needed


def add_link(g, a, b, kind, weight=1.0):
    """Add a link between memories a and b, or add a type to a link that already exists."""
    if g.has_edge(a, b):
        g[a][b]["types"][kind] = weight
    else:
        g.add_edge(a, b, types={kind: weight})


def embeddings(speaker):
    """One vector (384 numbers) per memory of one speaker. The speakers' names are removed first, so they don't count."""
    global model
    if model is None:
        model = SentenceTransformer(TOPIC_MODEL)
    names = f"{speaker['speaker']}|{speaker['other']}".lower()
    texts = [re.sub(names, " ", f["text"].lower()).strip() for f in speaker["facts"]]
    return model.encode(texts, normalize_embeddings=True, show_progress_bar=False)


def cosines(speaker):
    """Similarity between every pair of one speaker's memories."""
    vectors = embeddings(speaker)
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

    sim = cosines(speaker)

    # term: share a named entity, or 2 terms, or 1 concept and a similar meaning
    for (a, b), link in term_links(extract(speaker), sim).items():
        a, b = facts[a]["id"], facts[b]["id"]
        add_link(g, a, b, "term", link["weight"])
        g[a][b]["terms"] = link["terms"]
        g[a][b]["term_kind"] = link["kind"]

    # topic: similar meaning
    np.fill_diagonal(sim, 0)  # a memory is not similar to itself
    for a in range(len(facts)):
        closest = np.argsort(-sim[a])[:TOPIC_K]
        for b in closest:
            if sim[a, b] >= TOPIC_MIN:
                add_link(g, facts[a]["id"], facts[b]["id"], "topic", round(float(sim[a, b]), 3))
    return g


def attempts(speaker):
    """Match each dataset question to the memories it points to (by their "D1:3" pointers).
    Skips trick questions (category 5) and questions that only name the other speaker."""
    memories_at = {}  # pointer -> ids of the memories with that pointer
    for f in speaker["facts"]:
        for t in f["turns"]:
            memories_at.setdefault(t, []).append(f["id"])

    out = []
    for q in speaker["questions"]:
        if q["category"] == 5:  # adversarial: asks about the wrong person on purpose
            continue
        if speaker["other"] in q["question"] and speaker["speaker"] not in q["question"]:
            continue  # about the other speaker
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