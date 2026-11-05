"""Tests for the GNNExplainer step (src/explain_model.py). Run from the main folder: python -m unittest discover tests"""
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import networkx as nx
import numpy as np
import torch
from torch_geometric.data import Data

from explain_model import (FEATURE_GROUPS, explain_memory, group_scores, link_scores, links,
                           make_explainer, pick_memories, top_overlap)
from gcn_data import NUM_NODE_FEATURES, make_edge_index
from gcn_model import MemorySAGE


def line_patient(length=6, seed=0):
    """Memories 0 - 1 - ... in a line with random inputs, labels 0, 1, 2, 0, 1, 2, ... and memory 1
    asked, with the links in the order gcn_data.make_edge_index gives."""
    generator = torch.Generator().manual_seed(seed)
    return Data(x=torch.rand(length, NUM_NODE_FEATURES, generator=generator),
                edge_index=make_edge_index(nx.path_graph(length)),
                y=torch.arange(length) % 3, revealed=torch.arange(length) == 1,
                node_id=torch.arange(length))


class FixedModel(torch.nn.Module):
    """A model that always gives the same scores, whatever its inputs."""

    def __init__(self, scores):
        super().__init__()
        self.scores = scores

    def forward(self, x, edge_index):
        return self.scores


class TestLinks(unittest.TestCase):
    def test_links_follow_the_two_directions_of_the_edge_index(self):
        data = line_patient(4)
        self.assertEqual(links(data), [(0, 1), (1, 2), (2, 3)])

        # one score per link, the higher of its two directions
        edge_mask = torch.tensor([0.1, 0.7, 0.4, 0.2, 0.0, 0.9])
        self.assertTrue(torch.equal(link_scores(edge_mask), torch.tensor([0.7, 0.4, 0.9])))


class TestGroupScores(unittest.TestCase):
    def test_inputs_that_are_zero_do_not_count(self):
        scores = torch.zeros(NUM_NODE_FEATURES)
        present = torch.zeros(NUM_NODE_FEATURES, dtype=torch.bool)
        start, end = FEATURE_GROUPS["route"]
        scores[start + 2], present[start + 2] = 0.8, True
        start, _ = FEATURE_GROUPS["age"]
        scores[start], present[start] = 0.5, True

        groups = group_scores(scores, present)
        self.assertAlmostEqual(groups["route"], 0.8)
        self.assertAlmostEqual(groups["age"], 0.5)
        self.assertIsNone(groups["free recall"])

        # without present, every input counts, so the route one-hot is diluted
        self.assertAlmostEqual(group_scores(scores)["route"], 0.2)


class TestPickMemories(unittest.TestCase):
    def test_only_unasked_memories_the_model_gets_right(self):
        # labels 0, 1, 2, 0, 1, 2 with memory 1 asked; the model says 0, 1, 2, 1, 1, 2
        data = line_patient(6)
        scores = torch.nn.functional.one_hot(torch.tensor([0, 1, 2, 1, 1, 2]), 3).float()
        rows = pick_memories(FixedModel(scores), data, per_class=5, rng=np.random.default_rng(0))
        self.assertEqual(rows, [0, 2, 4, 5])

    def test_at_most_per_class_memories_of_each_label(self):
        data = line_patient(12)
        scores = torch.nn.functional.one_hot(data.y, 3).float()
        rows = pick_memories(FixedModel(scores), data, per_class=2, rng=np.random.default_rng(0))
        self.assertEqual(len(rows), 6)
        self.assertEqual(sorted(data.y[rows].tolist()), [0, 0, 1, 1, 2, 2])


class TestExplainMemory(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.model = MemorySAGE(input_dim=NUM_NODE_FEATURES, hidden_dim=8, dropout=0.0).eval()
        self.explainer = make_explainer(self.model, epochs=20)

    def test_links_out_of_the_models_reach_score_zero(self):
        # in the line 0 - 1 - ... - 5, memory 0 sees links (0, 1) and (1, 2) only
        data = line_patient(6)
        scores = link_scores(explain_memory(self.explainer, data, 0, explainer_seed=0)["edge_mask"])
        self.assertTrue((scores[:2] > 0).all())
        self.assertTrue((scores[2:] == 0).all())

    def test_the_same_seed_gives_the_same_explanation(self):
        data = line_patient(6)
        first = explain_memory(self.explainer, data, 2, explainer_seed=1)
        second = explain_memory(self.explainer, data, 2, explainer_seed=1)
        for key in ("edge_mask", "feature_scores", "own_feature_scores"):
            self.assertTrue(torch.equal(first[key], second[key]), key)
        self.assertTrue(torch.equal(first["own_present"], data.x[2] != 0))


class TestTopOverlap(unittest.TestCase):
    def test_only_links_with_a_score_are_compared(self):
        same = torch.tensor([0.9, 0.8, 0.7, 0.0])
        self.assertEqual(top_overlap(same, same), 1.0)
        self.assertAlmostEqual(top_overlap(same, torch.tensor([0.9, 0.0, 0.0, 0.8])), 1 / 2)
        self.assertIsNone(top_overlap(torch.zeros(4), same))


if __name__ == "__main__":
    unittest.main()
