"""Tests for the task 2 link scorer."""

import inspect
import os
import sys
import unittest

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from gcn_data import NUM_NODE_FEATURES
from link_data import NUM_LINK_FEATURES
from link_model import LinkScorer


class LinkScorerTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.x = torch.randn(4, NUM_NODE_FEATURES)
        self.edge_index = torch.tensor([[0, 1, 1, 2, 2, 3], [1, 0, 2, 1, 3, 2]], dtype=torch.long)
        self.link_index = torch.tensor([[0, 1, 2], [1, 2, 3]], dtype=torch.long)
        self.link_attr = torch.rand(3, NUM_LINK_FEATURES)
        self.model = LinkScorer(hidden_dim=16, dropout=0.25)

    def test_one_score_per_link(self):
        scores = self.model(self.x, self.edge_index, self.link_index, self.link_attr)
        self.assertEqual(tuple(scores.shape), (3,))

    def test_swapping_the_ends_of_a_link_gives_the_same_score(self):
        self.model.eval()
        forward = self.model(self.x, self.edge_index, self.link_index, self.link_attr)
        swapped = self.model(self.x, self.edge_index, self.link_index.flip(0), self.link_attr)
        self.assertTrue(torch.allclose(forward, swapped, atol=1e-6))

    def test_backward_computes_finite_gradients(self):
        scores = self.model(self.x, self.edge_index, self.link_index, self.link_attr)
        torch.nn.functional.binary_cross_entropy_with_logits(
            scores, torch.tensor([1.0, 0.0, 1.0])
        ).backward()
        gradients = [parameter.grad for parameter in self.model.parameters()]
        self.assertTrue(all(gradient is not None for gradient in gradients))
        self.assertTrue(all(torch.isfinite(gradient).all() for gradient in gradients))

    def test_probabilities_lie_between_0_and_1_and_keep_the_mode(self):
        self.model.train()
        probabilities = self.model.predict_proba(
            self.x, self.edge_index, self.link_index, self.link_attr
        )
        self.assertTrue(((probabilities >= 0) & (probabilities <= 1)).all())
        self.assertTrue(self.model.training)

    def test_gradients_repeat_exactly(self):
        # many links share a memory, which is where plain indexing loses exactness on CPU
        link_index = torch.randint(0, 4, (2, 500), generator=torch.Generator().manual_seed(1))
        link_attr = torch.rand(500, NUM_LINK_FEATURES)
        gradients = []
        for _ in range(5):
            torch.manual_seed(0)
            model = LinkScorer(hidden_dim=16, dropout=0.0)
            model(self.x, self.edge_index, link_index, link_attr).sum().backward()
            gradients.append(model.conv1.lin_l.weight.grad.clone())
        self.assertTrue(all(torch.equal(gradients[0], other) for other in gradients[1:]))

    def test_memories_without_links_are_supported(self):
        empty = torch.empty((2, 0), dtype=torch.long)
        scores = self.model(self.x, empty, self.link_index, self.link_attr)
        self.assertTrue(torch.isfinite(scores).all())

    def test_the_model_only_takes_real_life_inputs(self):
        parameters = list(inspect.signature(LinkScorer.forward).parameters)
        self.assertEqual(parameters, ["self", "x", "edge_index", "link_index", "link_attr"])

    def test_invalid_configuration_is_rejected(self):
        with self.assertRaises(ValueError):
            LinkScorer(hidden_dim=0)
        with self.assertRaises(ValueError):
            LinkScorer(dropout=1.0)


if __name__ == "__main__":
    unittest.main()
