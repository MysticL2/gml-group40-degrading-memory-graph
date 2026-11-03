"""Tests for freezing a graph to files and loading it back. Run from the main folder: python -m unittest discover tests"""
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import networkx as nx
import numpy as np

from adapter import freeze, load
from simulator import Simulator


def graph():
    """Five memories in the shape add_importance(load_graph(...)) gives, with links added in an
    order where g.edges and the neighbour order of a memory disagree."""
    g = nx.Graph(conv="conv-test", speaker="Test")
    for node in range(5):
        g.add_node(node, text=f"memory {node}, with a comma", session=node + 1, turns=[(node + 1, 3)],
                   date=None if node == 4 else f"day {node}", label=(None if node == 3 else "verbal"),
                   embedding=np.arange(4, dtype=np.float32) + node, questions=["q?"] if node % 2 else [],
                   episode=None, role=None, retold=False, mentions=1, significance=1)
    g.nodes[1].update(episode=0, role="central", retold=True, mentions=3, significance=5)
    g.nodes[4].update(episode=0, role="retelling", retold=True, mentions=3, significance=5)
    g.add_edge(3, 4, types={"conversation": 1.0})
    g.add_edge(0, 4, types={"conversation": 1.0, "term": 6.136, "topic": 0.678},
               terms=["culture", "japan"], term_kind="both")
    g.add_edge(4, 1, types={"topic": 0.555})
    g.add_edge(0, 2, types={"term": 2.61}, terms=["japan"], term_kind="entity")
    return g


class TestFreeze(unittest.TestCase):
    def setUp(self):
        self.g = graph()
        self.folder = tempfile.TemporaryDirectory()
        freeze(self.g, self.folder.name)
        self.loaded = load(self.folder.name, "conv-test")

    def tearDown(self):
        self.folder.cleanup()

    def test_files_follow_the_contract(self):
        self.assertEqual(sorted(os.listdir(self.folder.name)),
                         ["edges.csv", "embeddings.npy", "nodes.csv"])
        with open(os.path.join(self.folder.name, "nodes.csv"), encoding="utf-8") as f:
            header = f.readline().strip().split(",")
        for column in ("node_id", "person", "text", "session", "turn", "route", "mentions",
                       "episode", "has_question"):
            self.assertIn(column, header)

    def test_every_attribute_comes_back(self):
        self.assertEqual(self.loaded.graph, self.g.graph)
        for node in self.g:
            original, loaded = self.g.nodes[node], self.loaded.nodes[node]
            self.assertEqual(set(original), set(loaded))
            for key, value in original.items():
                if key == "embedding":
                    self.assertEqual(loaded[key].dtype, value.dtype)
                    np.testing.assert_array_equal(loaded[key], value)
                else:
                    self.assertEqual(loaded[key], value, key)
        for node_a, node_b, attributes in self.g.edges(data=True):
            self.assertEqual(self.loaded.edges[node_a, node_b], attributes)

    def test_order_of_memories_links_and_neighbours_is_kept(self):
        self.assertEqual(list(self.loaded.nodes), list(self.g.nodes))
        self.assertEqual(list(self.loaded.edges), list(self.g.edges))
        for node in self.g:
            self.assertEqual(list(self.loaded.adj[node]), list(self.g.adj[node]))
        for node_a, node_b, attributes in self.g.edges(data=True):
            self.assertEqual(list(self.loaded.edges[node_a, node_b]["types"]), list(attributes["types"]))

    def test_simulator_gives_the_same_patient(self):
        original = Simulator(self.g, calibration_runs=2).run("medium", 3)
        loaded = Simulator(self.loaded, calibration_runs=2).run("medium", 3)
        self.assertEqual(loaded.labels, original.labels)
        self.assertEqual(loaded.link_labels, original.link_labels)
        self.assertEqual(loaded.cue, original.cue)
        self.assertEqual(loaded.tries, original.tries)

    def test_ids_must_be_rows_of_the_embeddings(self):
        g = nx.relabel_nodes(self.g, {node: node + 10 for node in self.g})
        with tempfile.TemporaryDirectory() as folder, self.assertRaises(ValueError):
            freeze(g, folder)


if __name__ == "__main__":
    unittest.main()
