"""Tests for the true explanations (decisive links). Run from the main folder: python -m unittest discover tests"""
import os
import sys
import unittest
from types import SimpleNamespace

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import networkx as nx
import numpy as np

from explain_truth import decisive_links, link_distance
from simulator import Simulator
from test_simulator import graph


def patient(sim, seed_damage):
    """A made-up patient on a small map: the given starting damage, no toughness, damage level 1
    and erase threshold 0.95, with the labels the simulator gives it."""
    nodes = list(sim.g.nodes)
    run = SimpleNamespace(seed_damage=dict(zip(nodes, seed_damage)),
                          toughness=dict.fromkeys(nodes, 0.0), level=1.0, erase_threshold=0.95)
    run.labels = sim.labels_without(run, [])
    return run


class TestLabelsWithout(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(0)
        self.g = nx.connected_watts_strogatz_graph(120, 6, 0.2, seed=0)
        for node in self.g.nodes:
            self.g.nodes[node].update(session=int(rng.integers(1, 30)), questions=["q"])
        for node_a, node_b in self.g.edges:
            self.g[node_a][node_b]["types"] = {"topic": float(rng.uniform(0.5, 1.0))}
        self.sim = Simulator(self.g)

    def test_removing_no_links_gives_the_run_back(self):
        run = self.sim.run("medium", seed=0)
        self.assertEqual(self.sim.labels_without(run, []), run.labels)

        # the stored starting damage spreads into the final damage
        nodes = list(self.g.nodes)
        damage = self.sim.spread(np.array([run.seed_damage[node] for node in nodes]),
                                 np.array([run.toughness[node] for node in nodes]), run.level)
        np.testing.assert_allclose(damage, [run.damage[node] for node in nodes])

    def test_removing_links_leaves_the_simulator_alone(self):
        run = self.sim.run("severe", seed=1)
        self.sim.labels_without(run, list(self.g.edges)[:10])
        self.assertEqual(self.sim.g.number_of_edges(), self.g.number_of_edges())
        self.assertEqual(self.sim.run("severe", seed=1).labels, run.labels)

    def test_the_random_control_is_refused(self):
        sim = Simulator(self.g, shuffle_damage=True)
        with self.assertRaises(ValueError):
            sim.labels_without(sim.run("medium", seed=0), [])


class TestDecisiveLinks(unittest.TestCase):
    def test_a_cue_link_is_decisive_for_every_memory_its_chain_carries(self):
        # 0 - 1 - 2 in a line, 0 accessible, so 1 is cued by 0 and 2 through 1
        sim = Simulator(graph([1] * 3, links=[(0, 1), (1, 2)]), rounds=0, cue_threshold=0.1)
        run = patient(sim, [0.0, 0.5, 0.5])
        self.assertEqual(run.labels, {0: "accessible", 1: "hard", 2: "hard"})
        self.assertEqual(decisive_links(sim, run),
                         {1: {(0, 1): "lost"}, 2: {(0, 1): "lost", (1, 2): "lost"}})

    def test_a_link_can_be_decisive_through_the_damage_it_carries(self):
        # 0 is linked to the badly damaged 1 and the healthy 2. 0 takes on 0.3 x the average of
        # 1.0 and 0.0, so damage 0.45 makes it hard, cued by 2. Without its link to 1 it keeps 0.3
        # and is accessible, without its link to 2 it takes 0.6 and has no cue left, so it is lost
        sim = Simulator(graph([1] * 3, links=[(0, 1), (0, 2)]), rounds=1)
        run = patient(sim, [0.3, 1.0, 0.0])
        self.assertEqual(run.labels, {0: "hard", 1: "lost", 2: "accessible"})
        self.assertEqual(decisive_links(sim, run)[0], {(0, 1): "accessible", (0, 2): "lost"})


class TestLinkDistance(unittest.TestCase):
    def test_distance_counts_from_the_nearest_end(self):
        # 0 - 1 - 2 - 3 in a line, and 4 - 5 on their own
        g = graph([1] * 6, links=[(0, 1), (1, 2), (2, 3), (4, 5)])
        self.assertEqual(link_distance(g, 0, (0, 1)), 0)
        self.assertEqual(link_distance(g, 0, (1, 2)), 1)
        self.assertEqual(link_distance(g, 0, (2, 3)), 2)
        self.assertIsNone(link_distance(g, 0, (4, 5)))


if __name__ == "__main__":
    unittest.main()
