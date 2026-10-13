"""Load one person's memory graph with everything the models need, in one call.

Use it from another script in src/:
    from load_graph import load_graph
    g = load_graph()            # Caroline
    g = load_graph("Melanie")

Or run it to see what is inside:
    python src/load_graph.py

g is a networkx graph. Each memory (node) has:
    text        the fact
    session     the session it comes from (1, 2, ...)
    date        when that session took place, e.g. "1:56 pm on 8 May, 2023"
    turns       the lines it comes from, e.g. [(1, 3)] for "D1:3"
    label       route label: verbal, emotional, sensory or musical (None if not labelled yet)
    embedding   numpy vector of 384 numbers (the same one the topic links use)
    questions   the dataset questions that point to this memory
Each link (edge) has:
    types       {link type: weight}, e.g. {"term": 2.3, "topic": 0.61}
    terms, term_kind   only on term links
"""
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
from build_graph import attempts, build, embeddings
from load_locomo import find_person
from one_person import load_labels


def load_graph(name="Caroline", conv=None):
    person = find_person(name, conv)
    g = build(person)
    labels = load_labels(person)
    vectors = embeddings(person)

    for f in person["facts"]:
        node = g.nodes[f["id"]]
        node["date"] = person["dates"].get(f["session"])
        node["label"] = labels.get(f["id"], [None])[0]
        node["embedding"] = vectors[f["id"]]
        node["questions"] = []

    for a in attempts(person):
        for i in a["targets"]:
            g.nodes[i]["questions"].append(a["question"])
    return g


if __name__ == "__main__":
    g = load_graph(*sys.argv[1:3])
    print(g.graph["speaker"], ":", g.number_of_nodes(), "memories,", g.number_of_edges(), "links")
    print("Example memory 0:")
    for key, value in g.nodes[0].items():
        if key == "embedding":
            value = f"vector of {len(value)} numbers"
        print(f"  {key:<10} {value}")