"""Tests for converting simulator runs into GCN inputs."""

import os
import sys
import unittest

import networkx as nx
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from gcn_data import (
    ANSWER_FRACTION_COLUMN,
    NUM_NODE_FEATURES,
    REVEALED_COLUMN,
    make_edge_index,
    run_to_data,
)


def fake_graph():
    """A small healthy graph with non-consecutive ids."""
    graph = nx.Graph(conv="test-conv", speaker="Test")
    graph.add_node(
        10,
        embedding=torch.zeros(384),
        label="verbal",
        session=1,
        group=None,
        mentions=1,
    )
    graph.add_node(
        20,
        embedding=torch.ones(384),
        label="musical",
        session=2,
        group=3,
        mentions=2,
    )
    graph.add_node(
        30,
        embedding=torch.full((384,), 2.0),
        label="emotional",
        session=4,
        group=3,
        mentions=2,
    )
    graph.add_edges_from(((10, 20), (20, 30)))
    return graph


def fake_run():
    return {
        "seed": 7,
        "settings": {"tries": 5},
        "y": {10: 0, 20: 1, 30: 2},
        # Node 20's perfect but hidden result must not enter its features.
        "answers": {10: 4, 20: 5, 30: 0},
        "revealed": {10: True, 20: False, 30: True},
        # These hidden fields deliberately contain tempting information.
        "state": {10: "strong", 20: "weak", 30: "erased"},
        "edge_y": {(10, 20): 1, (20, 30): 0},
    }


class GCNDataTests(unittest.TestCase):
    def setUp(self):
        self.graph = fake_graph()
        self.run = fake_run()
        self.data = run_to_data(self.graph, self.run)

    def test_shapes(self):
        self.assertEqual(tuple(self.data.x.shape), (3, NUM_NODE_FEATURES))
        self.assertEqual(tuple(self.data.y.shape), (3,))
        self.assertEqual(tuple(self.data.edge_index.shape), (2, 4))
        self.assertEqual(tuple(self.data.revealed.shape), (3,))

    def test_targets_and_node_ids_follow_sorted_node_order(self):
        self.assertEqual(self.data.node_id.tolist(), [10, 20, 30])
        self.assertEqual(self.data.y.tolist(), [0, 1, 2])
        self.assertEqual(self.data.seed.tolist(), [7])

    def test_edges_are_mapped_to_rows_and_made_undirected(self):
        pairs = set(map(tuple, self.data.edge_index.t().tolist()))
        self.assertEqual(pairs, {(0, 1), (1, 0), (1, 2), (2, 1)})

    def test_only_revealed_answers_enter_features(self):
        answer_fraction = self.data.x[:, ANSWER_FRACTION_COLUMN]
        revealed_feature = self.data.x[:, REVEALED_COLUMN]

        self.assertTrue(torch.allclose(answer_fraction, torch.tensor([0.8, 0.0, 0.0])))
        self.assertTrue(torch.equal(revealed_feature, torch.tensor([1.0, 0.0, 1.0])))
        self.assertTrue(torch.equal(self.data.revealed, torch.tensor([True, False, True])))

    def test_hidden_simulator_fields_are_not_stored(self):
        self.assertFalse(hasattr(self.data, "state"))
        self.assertFalse(hasattr(self.data, "edge_y"))

    def test_features_are_finite(self):
        self.assertTrue(torch.isfinite(self.data.x).all())

    def test_missing_node_result_is_rejected(self):
        del self.run["y"][30]
        with self.assertRaisesRegex(ValueError, "missing nodes"):
            run_to_data(self.graph, self.run)

    def test_invalid_target_is_rejected(self):
        self.run["y"][30] = 3
        with self.assertRaisesRegex(ValueError, "target labels"):
            run_to_data(self.graph, self.run)

    def test_edge_index_for_graph_without_edges(self):
        graph = nx.Graph()
        graph.add_node(4)
        edge_index = make_edge_index(graph)
        self.assertEqual(tuple(edge_index.shape), (2, 0))


if __name__ == "__main__":
    unittest.main()
