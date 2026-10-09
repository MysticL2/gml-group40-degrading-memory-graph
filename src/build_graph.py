"""Turn one speaker's facts into a memory graph with three link types.

Two memories are linked when they are (a link can have more than one type, and keeps all of them):
  conversation  from the same session, at most CONV_WINDOW lines apart
  term          about the same named entity, or sharing 2 terms, or sharing 1 concept and
                similar in meaning (see terms.py)
  topic         similar in meaning: each memory is linked to its most similar memory,
                plus up to TOPIC_K - 1 more if they score at least TOPIC_MIN

All settings are in config.py so the group can change them and re-run.
"""
import re
from collections import Counter
from itertools import combinations

import networkx as nx
import numpy as np
from sentence_transformers import SentenceTransformer

from config import CONV_WINDOW, OLD_ENTITY_MAX_SHARE, OLD_NOT_NAMES, TOPIC_K, TOPIC_MIN, TOPIC_MODEL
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


def names_in(text, exclude):
    """Old rule: capitalised words in a fact (except the first word), as a rough guess at names and places."""
    found = set()
    for word in text.split()[1:]:  # the first word is capitalised anyway
        word = word.strip(".,;:!?'\"()").replace("'s", "")
        if re.fullmatch(r"[A-Z][a-z]{2,}", word) and word not in exclude and word not in OLD_NOT_NAMES:
            found.add(word)
    return found


def old_entity_links(speaker):
    """Old rule, no longer used for the graph: {(a, b): number of shared capitalised words}."""
    facts = speaker["facts"]
    exclude = {speaker["speaker"], speaker["other"]}
    names = [names_in(f["text"], exclude) for f in facts]
    counts = Counter(name for found in names for name in found)
    too_common = {name for name, c in counts.items() if c > OLD_ENTITY_MAX_SHARE * len(facts)}
    links = {}
    for a, b in combinations(range(len(facts)), 2):
        shared = (names[a] & names[b]) - too_common
        if shared:
            links[(a, b)] = len(shared)
    return links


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

    # the speakers' names are removed before measuring similarity, so they don't count
    speaker_names = f"{speaker['speaker']}|{speaker['other']}".lower()
    texts = [re.sub(speaker_names, " ", f["text"].lower()).strip() for f in facts]
    sim = similarity(texts)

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