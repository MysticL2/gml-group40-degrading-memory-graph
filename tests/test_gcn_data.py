"""Tests for converting simulator runs into GCN inputs."""

import os
import sys
import unittest
from types import SimpleNamespace

import networkx as nx
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from gcn_data import (
    CUED_RECALL_COLUMN,
    FREE_RECALL_COLUMN,
    NO_RECALL_COLUMN,
    NUM_NODE_FEATURES,
    REVEALED_COLUMN,
    make_edge_index,
    make_splits,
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
        retold=False,
        mentions=1,
        questions=["q"],
    )
    graph.add_node(
        20,
        embedding=torch.ones(384),
        label="musical",
        session=2,
        retold=True,
        mentions=2,
        questions=["q"],
    )
    graph.add_node(
        30,
        embedding=torch.full((384,), 2.0),
        label="emotional",
        session=4,
        retold=True,
        mentions=2,
        questions=["q"],
    )
    graph.add_edge(10, 20, types={"conversation": 1.0})
    graph.add_edge(20, 30, types={"topic": 0.7})
    return graph


def fake_run():
    return SimpleNamespace(
        severity="medium",
        labels={10: "accessible", 20: "hard", 30: "lost"},
        observed=[10, 30],
        tries={
            10: ["free_recall"] * 4 + ["no_recall"],
            30: ["no_recall"] * 5,
        },
        # These hidden fields deliberately contain tempting information.
        damage={10: 0.1, 20: 0.5, 30: 1.0},
        link_labels={(10, 20): "working", (20, 30): "broken"},
    )


class GCNDataTests(unittest.TestCase):
    def setUp(self):
        self.graph = fake_graph()
        self.run = fake_run()
        self.data = run_to_data(self.graph, self.run, seed=7)

    def test_shapes(self):
        self.assertEqual(tuple(self.data.x.shape), (3, NUM_NODE_FEATURES))
        self.assertEqual(tuple(self.data.y.shape), (3,))
        self.assertEqual(tuple(self.data.edge_index.shape), (2, 4))
        self.assertEqual(tuple(self.data.revealed.shape), (3,))

    def test_targets_and_node_ids_follow_sorted_node_order(self):
        self.assertEqual(self.data.node_id.tolist(), [10, 20, 30])
        self.assertEqual(self.data.y.tolist(), [0, 1, 2])
        self.assertEqual(self.data.seed.tolist(), [7])
        self.assertEqual(self.data.severity, "medium")

    def test_edges_are_mapped_to_rows_and_made_undirected(self):
        pairs = set(map(tuple, self.data.edge_index.t().tolist()))
        self.assertEqual(pairs, {(0, 1), (1, 0), (1, 2), (2, 1)})

    def test_only_observed_recall_tries_enter_features(self):
        free = self.data.x[:, FREE_RECALL_COLUMN]
        cued = self.data.x[:, CUED_RECALL_COLUMN]
        failed = self.data.x[:, NO_RECALL_COLUMN]
        revealed_feature = self.data.x[:, REVEALED_COLUMN]

        self.assertTrue(torch.allclose(free, torch.tensor([0.8, 0.0, 0.0])))
        self.assertTrue(torch.equal(cued, torch.tensor([0.0, 0.0, 0.0])))
        self.assertTrue(torch.allclose(failed, torch.tensor([0.2, 0.0, 1.0])))
        self.assertTrue(torch.equal(revealed_feature, torch.tensor([1.0, 0.0, 1.0])))
        self.assertTrue(torch.equal(self.data.revealed, torch.tensor([True, False, True])))

    def test_hidden_simulator_fields_are_not_stored(self):
        self.assertFalse(hasattr(self.data, "damage"))
        self.assertFalse(hasattr(self.data, "link_labels"))

    def test_features_are_finite(self):
        self.assertTrue(torch.isfinite(self.data.x).all())

    def test_missing_node_result_is_rejected(self):
        del self.run.labels[30]
        with self.assertRaisesRegex(ValueError, "missing nodes"):
            run_to_data(self.graph, self.run, seed=7)

    def test_invalid_target_is_rejected(self):
        self.run.labels[30] = "unknown"
        with self.assertRaisesRegex(ValueError, "invalid target labels"):
            run_to_data(self.graph, self.run, seed=7)

    def test_every_severity_for_a_patient_stays_in_the_same_split(self):
        splits = make_splits(
            self.graph,
            n_runs=5,
            severities=("mild", "severe"),
            calibration_runs=1,
        )
        self.assertEqual({name: len(graphs) for name, graphs in splits.items()}, {
            "train": 6,
            "val": 2,
            "test": 2,
        })
        seeds = {
            name: {int(data.seed.item()) for data in graphs}
            for name, graphs in splits.items()
        }
        self.assertTrue(seeds["train"].isdisjoint(seeds["val"]))
        self.assertTrue(seeds["train"].isdisjoint(seeds["test"]))
        self.assertTrue(seeds["val"].isdisjoint(seeds["test"]))

    def test_edge_index_for_graph_without_edges(self):
        graph = nx.Graph()
        graph.add_node(4)
        edge_index = make_edge_index(graph)
        self.assertEqual(tuple(edge_index.shape), (2, 0))


if __name__ == "__main__":
    unittest.main()
