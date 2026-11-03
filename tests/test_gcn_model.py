"""Tests for the two-layer memory networks (GCN and GraphSAGE)."""

import os
import sys
import unittest

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from gcn_data import NUM_NODE_FEATURES
from gcn_model import MemoryGCN, MemorySAGE


class MemoryGCNTests(unittest.TestCase):
    model_class = MemoryGCN

    def setUp(self):
        torch.manual_seed(0)
        self.x = torch.randn(4, NUM_NODE_FEATURES)
        self.edge_index = torch.tensor(
            [[0, 1, 1, 2, 2, 3], [1, 0, 2, 1, 3, 2]],
            dtype=torch.long,
        )
        self.labels = torch.tensor([0, 1, 2, 0], dtype=torch.long)
        self.model = self.model_class(hidden_dim=16, dropout=0.25)

    def test_output_shape(self):
        logits = self.model(self.x, self.edge_index)
        self.assertEqual(tuple(logits.shape), (4, 3))

    def test_backward_computes_finite_gradients(self):
        logits = self.model(self.x, self.edge_index)
        loss = torch.nn.functional.cross_entropy(logits, self.labels)
        loss.backward()

        gradients = [parameter.grad for parameter in self.model.parameters()]
        self.assertTrue(all(gradient is not None for gradient in gradients))
        self.assertTrue(all(torch.isfinite(gradient).all() for gradient in gradients))

    def test_eval_mode_is_deterministic(self):
        self.model.eval()
        first = self.model(self.x, self.edge_index)
        second = self.model(self.x, self.edge_index)
        self.assertTrue(torch.equal(first, second))

    def test_probabilities_sum_to_one(self):
        probabilities = self.model.predict_proba(self.x, self.edge_index)
        self.assertEqual(tuple(probabilities.shape), (4, 3))
        self.assertTrue(
            torch.allclose(probabilities.sum(dim=1), torch.ones(4), atol=1e-6)
        )

    def test_predict_proba_restores_training_mode(self):
        self.model.train()
        self.model.predict_proba(self.x, self.edge_index)
        self.assertTrue(self.model.training)

    def test_isolated_node_is_supported(self):
        x = torch.randn(1, NUM_NODE_FEATURES)
        edge_index = torch.empty((2, 0), dtype=torch.long)
        logits = self.model(x, edge_index)
        self.assertEqual(tuple(logits.shape), (1, 3))
        self.assertTrue(torch.isfinite(logits).all())

    def test_invalid_configuration_is_rejected(self):
        with self.assertRaises(ValueError):
            self.model_class(hidden_dim=0)
        with self.assertRaises(ValueError):
            self.model_class(dropout=1.0)


class MemorySAGETests(MemoryGCNTests):
    """Every test above, run on the GraphSAGE version."""

    model_class = MemorySAGE

    def test_own_features_have_their_own_weight(self):
        # SAGEConv keeps the memory itself (lin_r) apart from the mean of its neighbours (lin_l)
        for conv in (self.model.conv1, self.model.conv2):
            self.assertTrue(conv.root_weight)
            self.assertIsNot(conv.lin_r, conv.lin_l)


if __name__ == "__main__":
    unittest.main()
