"""Tests for converting simulator runs into link-status inputs (task 2)."""

import math
import os
import sys
import unittest
from types import SimpleNamespace

import networkx as nx
import torch
from torch_geometric.loader import DataLoader

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from gcn_data import run_to_data
from link_data import (
    NUM_LINK_FEATURES,
    make_link_attr,
    make_link_splits,
    run_to_link_data,
)


def fake_graph():
    """Four memories with non-consecutive ids and all three link types."""
    graph = nx.Graph(conv="test-conv", speaker="Test")
    for node, label, session in ((10, "verbal", 1), (20, "musical", 2), (30, "emotional", 3),
                                 (40, "sensory", 4)):
        graph.add_node(node, embedding=torch.full((384,), float(session)), label=label,
                       session=session, retold=False, mentions=1, questions=["q"])
    graph.add_edge(10, 20, types={"conversation": 1.0})
    graph.add_edge(20, 30, types={"term": 4.0, "topic": 0.7})
    graph.add_edge(30, 40, types={"term": 2.0})
    return graph


def fake_run():
    return SimpleNamespace(
        severity="medium",
        labels={10: "accessible", 20: "hard", 30: "lost", 40: "hard"},
        observed=[10],
        tries={10: ["free_recall"] * 5},
        link_labels={(10, 20): "working", (20, 30): "broken", (30, 40): "broken"},
        hops={20: 1, 40: 2},
        # hidden fields that must not end up among the inputs
        damage={10: 0.1, 20: 0.5, 30: 0.9, 40: 0.5},
        strength={(10, 20): 0.4, (20, 30): 0.05, (30, 40): 0.02},
    )


# 20 and 40 tell the same story
STORY = {10: [10], 20: [20, 40], 30: [30], 40: [20, 40]}


class LinkDataTests(unittest.TestCase):
    def setUp(self):
        self.graph = fake_graph()
        self.run = fake_run()
        self.data = run_to_link_data(self.graph, self.run, seed=3, story=STORY)

    def test_links_follow_the_graph_order_as_row_positions(self):
        self.assertEqual(self.data.link_index.t().tolist(), [[0, 1], [1, 2], [2, 3]])

    def test_link_features_are_type_flags_then_scaled_weights(self):
        self.assertEqual(tuple(self.data.link_attr.shape), (3, NUM_LINK_FEATURES))
        expected = torch.tensor([
            [1, 0, 0, 1.0, 0.0, 0.0],
            [0, 1, 1, 0.0, 1.0, 0.7],   # term 4.0 is the largest, so it becomes 1
            [0, 1, 0, 0.0, 0.5, 0.0],
        ])
        self.assertTrue(torch.allclose(self.data.link_attr, expected))
        self.assertLessEqual(float(self.data.link_attr.max()), 1.0)

    def test_targets_follow_the_simulator(self):
        self.assertEqual(self.data.link_y.tolist(), [1.0, 0.0, 0.0])
        self.assertEqual(self.data.hops.tolist()[:2] + self.data.hops.tolist()[3:], [0.0, 1.0, 2.0])
        self.assertTrue(math.isinf(self.data.hops[2]))
        self.assertEqual(self.data.story_index.tolist(), [0, 1, 2, 1])

    def test_a_link_is_observed_when_either_end_was_asked(self):
        self.assertEqual(self.data.link_observed.tolist(), [True, False, False])

    def test_memory_inputs_are_the_same_as_for_task_1(self):
        task_1 = run_to_data(self.graph, self.run, seed=3)
        self.assertTrue(torch.equal(self.data.x, task_1.x))
        self.assertTrue(torch.equal(self.data.edge_index, task_1.edge_index))

    def test_hidden_simulator_fields_are_not_stored(self):
        for name in ("damage", "strength", "broken", "cue", "link_labels"):
            self.assertFalse(hasattr(self.data, name), name)

    def test_batching_shifts_link_and_story_rows(self):
        batch = next(iter(DataLoader([self.data, self.data], batch_size=2)))
        self.assertEqual(batch.link_index.t().tolist()[3:], [[4, 5], [5, 6], [6, 7]])
        self.assertEqual(batch.story_index.tolist()[4:], [4, 5, 6, 5])

    def test_a_link_without_a_label_is_rejected(self):
        del self.run.link_labels[(20, 30)]
        with self.assertRaisesRegex(ValueError, "working/broken"):
            run_to_link_data(self.graph, self.run, seed=3, story=STORY)

    def test_graph_without_links(self):
        graph = nx.Graph()
        graph.add_node(1)
        link_index, link_attr = make_link_attr(graph)
        self.assertEqual(tuple(link_index.shape), (2, 0))
        self.assertEqual(tuple(link_attr.shape), (0, NUM_LINK_FEATURES))

    def test_every_severity_of_a_patient_stays_in_the_same_split(self):
        splits = make_link_splits(self.graph, n_runs=5, severities=("mild", "severe"),
                                  calibration_runs=1)
        self.assertEqual({name: len(graphs) for name, graphs in splits.items()},
                         {"train": 6, "val": 2, "test": 2})
        seeds = {name: {int(data.seed.item()) for data in graphs} for name, graphs in splits.items()}
        self.assertTrue(seeds["train"].isdisjoint(seeds["test"]))
        self.assertTrue(seeds["val"].isdisjoint(seeds["test"]))


if __name__ == "__main__":
    unittest.main()
