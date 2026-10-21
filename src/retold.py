"""Mark the memories that are retellings of the same story, so the simulator can treat them as one memory.

A person often tells the same event in several sessions (Calvin: the Frank Ocean tour, in 5 sessions).
Those facts are one memory told more than once, so they should be damaged together, and the memory is as
old as its first telling. The groups come from analysis/repeated_memories.py (topic similarity of at least
0.7, different sessions), so there is one rule for "the same memory" in the whole repo.

A carer would know which stories a person keeps retelling, so the groups are part of the healthy map,
not of the hidden damage. The model may see them.

    from load_graph import load_graph
    from retold import add_retold
    g = add_retold(load_graph())
"""
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "analysis"))
from load_locomo import find_person
from repeated_memories import repeat_groups


def add_retold(g):
    """Give every memory of g two attributes and return g:
        group     id of its retold group (the same for every telling), or None if it is told once
        mentions  number of sessions the memory is told in (1 if told once)
    """
    person = find_person(g.graph["speaker"], g.graph["conv"])
    groups, _ = repeat_groups(person)
    for i in g:
        g.nodes[i]["group"] = None
        g.nodes[i]["mentions"] = 1
    for n, grp in enumerate(groups):
        for i in grp["members"]:
            g.nodes[i]["group"] = n
            g.nodes[i]["mentions"] = len(grp["sessions"])
    return g
