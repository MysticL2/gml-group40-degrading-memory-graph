"""Tests for scoring the explanations (src/score_explanations.py) and the link helpers of
src/explain_model.py. Run from the main folder: python -m unittest discover tests"""
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import numpy as np
import torch

from explain_model import FEATURE_GROUPS, necessity, predict_without, ranked, reach
from score_explanations import agreement, honesty, permutation_importance
from test_explain_model import line_patient


class DegreeModel(torch.nn.Module):
    """A model whose label for a memory is its number of links, at most 2."""

    def forward(self, x, edge_index):
        degree = torch.bincount(edge_index[1], minlength=x.shape[0]).clamp(max=2)
        return torch.nn.functional.one_hot(degree, 3).float()


class AgeModel(torch.nn.Module):
    """A model that only looks at age: label 0 below 0.5, else 2."""

    def forward(self, x, edge_index):
        age = x[:, FEATURE_GROUPS["age"][0]]
        return torch.nn.functional.one_hot((age >= 0.5).long() * 2, 3).float()


class TestLinkHelpers(unittest.TestCase):
    def test_reach_splits_own_and_neighbours_links(self):
        # 0 - 1 - 2 - 3 - 4: memory 1 owns links 0 and 1, and sees its neighbours' link 2 (2 - 3)
        own, further = reach(line_patient(5), 1)
        self.assertEqual((own, further), ([0, 1], [2]))

    def test_ties_are_broken_at_random(self):
        firsts = {ranked(torch.ones(4), [0, 1, 2, 3], np.random.default_rng(seed))[0]
                  for seed in range(20)}
        self.assertGreater(len(firsts), 1)
        self.assertEqual(ranked(torch.tensor([0.1, 0.9, 0.5]), [0, 1, 2],
                                np.random.default_rng(0)), [1, 2, 0])

    def test_taking_links_off_changes_what_the_model_sees(self):
        data = line_patient(4)
        model = DegreeModel()
        self.assertEqual(predict_without(model, data, 1, []), 2)
        self.assertEqual(predict_without(model, data, 1, [0]), 1)
        self.assertTrue(necessity(model, data, 1, [0, 2], k=1))
        self.assertFalse(necessity(model, data, 1, [2, 0], k=1))


class TestAgreement(unittest.TestCase):
    def test_hit_and_roc_auc_on_a_hand_made_memory(self):
        # memory 1 on the line 0 - 1 - 2 - 3: decisive link 0, GNNExplainer prefers link 1
        data = line_patient(4)
        memories = {(0, "medium", 1): {"node": 1, "label": 1,
                                        "link_scores": torch.tensor([0.1, 0.9, 0.5])}}
        hits, aucs, by_label, own_hits, count, _ = agreement(
            {(0, "medium"): data}, memories, {(0, "medium", 1): {0}}, np.random.default_rng(0))
        self.assertEqual(count, 1)
        self.assertEqual(hits["GNNExplainer"], 0.0)
        self.assertEqual(aucs["GNNExplainer"], 0.0)
        self.assertEqual(aucs["own links first"], 0.75)
        self.assertEqual(by_label["GNNExplainer"][1], 0.0)
        self.assertEqual(own_hits["GNNExplainer"], 0.0)

    def test_memories_without_a_decisive_link_are_left_out(self):
        memories = {(0, "medium", 1): {"node": 1, "label": 0, "link_scores": torch.ones(3)}}
        count = agreement({(0, "medium"): line_patient(4)}, memories, {(0, "medium", 1): set()},
                          np.random.default_rng(0))[4]
        self.assertEqual(count, 0)


class TestHonesty(unittest.TestCase):
    def test_taking_the_decisive_link_off_is_noticed(self):
        # the degree model changes memory 1's label whenever one of its own links goes
        data = line_patient(4)
        memories = {(0, "medium", 1): {"node": 1, "label": 2,
                                        "link_scores": torch.tensor([0.9, 0.1, 0.5])}}
        changed, off, count = honesty(DegreeModel(), {(0, "medium"): data}, memories,
                                      {(0, "medium", 1): {0}}, np.random.default_rng(0))
        self.assertEqual(count, 1)
        self.assertEqual(changed["GNNExplainer", 1], 1.0)
        self.assertEqual(off["answer key"], 1.0)
        self.assertEqual(off["random own"], 1.0)


class TestPermutationImportance(unittest.TestCase):
    def test_only_the_inputs_the_model_uses_matter(self):
        data = line_patient(12)
        changed = permutation_importance(AgeModel(), [data], repeats=3,
                                         rng=np.random.default_rng(0))
        self.assertGreater(changed["age"], 0)
        for group in ("route", "text", "retold", "mentions", "tries"):
            self.assertEqual(changed[group], 0.0, group)


if __name__ == "__main__":
    unittest.main()
