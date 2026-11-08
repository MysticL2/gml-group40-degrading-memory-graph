"""The true explanation of every memory's label in one simulated patient, to score GNNExplainer
against.

A link is decisive for a memory when removing it from the map changes the memory's label in the
same patient (Simulator.labels_without keeps the starting damage and the severity setup, and runs
the spread and the cue test again). Example (patient 0, medium, leak 0.3): hard memory 43 has 6
links, and only removing the one to accessible memory 19 changes it, to lost.

A link can be decisive for a memory it doesn't touch, when it carries damage or a chain further
out. A model with two graph layers only sees a memory's own links and its neighbours' links
(distance 0 and 1, MODEL_REACH).

This is hidden truth, like the labels: it is only used to score explanations, never as a model
input.

Usage example:
    sim = Simulator(load_frozen("Calvin", "conv-50"))
    run = sim.run("medium", seed=0)
    decisive = decisive_links(sim, run)    # {43: {(19, 43): "lost"}, ...}
"""
import networkx as nx

# The furthest a link can be from a memory and still reach it in a model with two graph layers
MODEL_REACH = 1


def decisive_links(sim, run):
    """The decisive links of every memory, with the label removing each one gives, as
    {memory: {(smaller id, larger id): new label}}. Memories without one are left out. Runs the
    patient again once per link of the map (540 times for Calvin)."""
    decisive = {}

    # Take out one link at a time, and keep it for every memory whose label changes
    for link in sim.g.edges:
        link = tuple(sorted(link))
        labels = sim.labels_without(run, [link])
        for node, label in labels.items():
            if label != run.labels[node]:
                decisive.setdefault(node, {})[link] = label

    return decisive


def link_distance(g, node, link, lengths=None):
    """How far a link is from a memory: 0 for its own links, 1 for its neighbours' links, and so
    on, or None when the link can't be reached from it. lengths are the memory's shortest path
    lengths, if already computed."""
    if lengths is None:
        lengths = nx.single_source_shortest_path_length(g, node)
    ends = [lengths[end] for end in link if end in lengths]

    return min(ends) if ends else None
