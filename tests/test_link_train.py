"""Tests for the task 2 scores, the cue ranking and training."""

import os
import sys
import tempfile
import unittest

import torch
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from gcn_train import TrainingConfig
from link_model import LinkScorer
from gcn_model import MemorySAGE
from link_train import (
    cue_hits,
    end_to_end_cues,
    evaluate_links,
    fit_links,
    link_metrics,
    link_pos_weight,
    link_scores,
    summarise_cues,
    summarise_end_to_end,
)

INF = float("inf")


class LinkScoreTests(unittest.TestCase):
    def test_perfect_ranking(self):
        report = link_scores(torch.tensor([0.9, 0.8, 0.3, 0.1]), torch.tensor([1, 1, 0, 0]))
        self.assertEqual((report["roc_auc"], report["average_precision"]), (1.0, 1.0))
        self.assertEqual(report["share_working"], 0.5)

    def test_one_class_has_no_auc(self):
        report = link_scores(torch.tensor([0.9, 0.2]), torch.tensor([1, 1]))
        self.assertIsNone(report["roc_auc"])
        self.assertEqual(report["share_working"], 1.0)

    def test_observed_and_unobserved_links_are_scored_apart(self):
        report = link_metrics(
            torch.tensor([0.9, 0.1, 0.8, 0.2]),
            torch.tensor([1, 0, 1, 0]),
            torch.tensor([True, True, False, False]),
        )
        self.assertEqual([report[s]["n"] for s in ("unobserved", "observed", "all")], [2, 2, 4])


class CueRankingTests(unittest.TestCase):
    """A hand-made patient. 0 is accessible, 3 is lost, the rest are hard; 5 and 6 tell one
    story. Each hard memory tests one case of the rule (see the comments)."""

    def setUp(self):
        links = [
            # (a, b, works, score)
            (0, 1, 1, 0.90),   # 1: the top link leads to accessible 0 -> hit
            (1, 3, 1, 0.50),
            (0, 4, 1, 0.20),   # 4: a valid cue exists, but the top link leads to lost 3 -> miss
            (3, 4, 1, 0.80),
            (1, 2, 0, 0.85),   # 2: the top link is broken -> miss (2-4 would have worked)
            (2, 4, 1, 0.10),
            (5, 6, 1, 0.99),   # 5: the link to its own story is skipped, so 0-5 is picked -> hit
            (0, 5, 1, 0.50),
            (3, 7, 1, 0.70),   # 7: only a lost neighbour, no valid cue; same for 6
        ]
        self.inputs = dict(
            probabilities=torch.tensor([score for *_, score in links]),
            link_index=torch.tensor([[a for a, *_ in links], [b for _, b, *_ in links]]),
            working=torch.tensor([float(works) for _, _, works, _ in links]),
            labels=torch.tensor([0, 1, 1, 2, 1, 1, 1, 1]),
            hops=torch.tensor([0, 1, 2, INF, 1, 1, 1, 1]),
            story_index=torch.tensor([0, 1, 2, 3, 4, 5, 5, 7]),
            # memory 1 was asked about
            revealed=torch.tensor([False, True, False, False, False, False, False, False]),
        )
        self.counts = cue_hits(**self.inputs)

    def test_hits_misses_and_memories_without_a_cue(self):
        self.assertEqual(self.counts["all"], {"hard": 6, "with_valid_cue": 4, "hits": 2})

    def test_asked_memories_are_left_out_of_the_unobserved_count(self):
        self.assertEqual(self.counts["unobserved"], {"hard": 5, "with_valid_cue": 3, "hits": 1})

    def test_task1_weights_steer_the_pick_away_from_unrecallable_memories(self):
        # a stand-in for task 1's P(accessible): 1 for accessible 0, 0 for lost 3, 0.5 for the rest.
        # Memory 4's top link (0.8) leads to lost 3, so 0.8 x 0 loses to its link to 0 (0.2 x 1)
        weights = torch.tensor([1.0, 0.5, 0.5, 0.0, 0.5, 0.5, 0.5, 0.5])
        counts = cue_hits(**self.inputs, endpoint_weight=weights)
        self.assertEqual(counts["all"], {"hard": 6, "with_valid_cue": 4, "hits": 3})
        self.assertEqual(counts["unobserved"], {"hard": 5, "with_valid_cue": 3, "hits": 2})

    def test_end_to_end_counts_task1_misses_and_false_alarms(self):
        # task 1 calls 0 (truly accessible), 1, 3 (truly lost), 4 and 5 hard; it misses hard 2.
        # Hard 6 and 7 have no valid cue, so they are not eligible, whatever task 1 says
        weights = torch.tensor([1.0, 0.5, 0.5, 0.0, 0.5, 0.5, 0.5, 0.5])
        predicted = torch.tensor([1, 1, 0, 1, 1, 1, 0, 0])
        counts = end_to_end_cues(**self.inputs, predicted=predicted, endpoint_weight=weights)
        self.assertEqual(
            {key: counts["all"][key] for key in ("eligible", "found", "hits", "called_hard")},
            {"eligible": 4, "found": 3, "hits": 3, "called_hard": 5},
        )
        self.assertEqual(
            [counts["all"][f"called_hard_truly_{name}"] for name in ("accessible", "hard", "lost")],
            [1, 3, 1],
        )
        # memory 1 was asked about, so it is left out of the unobserved counts
        self.assertEqual(
            {key: counts["unobserved"][key] for key in ("eligible", "found", "hits", "called_hard")},
            {"eligible": 3, "found": 2, "hits": 2, "called_hard": 4},
        )
        report = summarise_end_to_end(counts)["all"]
        self.assertEqual((report["hit_rate"], report["coverage"]), (0.75, 0.75))
        self.assertEqual(report["precision"], 0.6)

    def test_hit_at_1_is_out_of_memories_that_have_a_valid_cue(self):
        report = summarise_cues(self.counts)
        self.assertEqual(report["all"]["hit_at_1"], 0.5)
        self.assertAlmostEqual(report["all"]["share_with_valid_cue"], 4 / 6)


def tiny_graph(seed):
    generator = torch.Generator().manual_seed(seed)
    link_index = torch.tensor([[0, 1, 2], [1, 2, 3]])
    return Data(
        x=torch.randn(4, 395, generator=generator),
        edge_index=torch.cat((link_index, link_index.flip(0)), dim=1),
        link_index=link_index,
        link_attr=torch.rand(3, 6, generator=generator),
        link_y=torch.tensor([1.0, 0.0, 1.0]),
        link_observed=torch.tensor([False, False, True]),
        y=torch.tensor([0, 1, 2, 1]),
        hops=torch.tensor([0.0, 1.0, INF, 2.0]),
        story_index=torch.arange(4),
        revealed=torch.tensor([False, False, True, False]),
    )


class LinkTrainingTests(unittest.TestCase):
    def test_working_links_are_weighted_by_the_training_balance(self):
        graphs = [Data(link_y=torch.tensor([1.0, 1.0, 1.0, 0.0]))]
        self.assertAlmostEqual(float(link_pos_weight(graphs)), 1 / 3)

    def test_fit_restores_the_best_checkpoint(self):
        torch.manual_seed(0)
        model = LinkScorer(hidden_dim=8, dropout=0.0)
        config = TrainingConfig(max_epochs=4, batch_size=2, patience=2)
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "best.pt")
            result = fit_links(model, [tiny_graph(0), tiny_graph(1)], [tiny_graph(2)], path, config)
            checkpoint = torch.load(path, weights_only=False)
        self.assertEqual(result["best_epoch"], checkpoint["epoch"])
        self.assertFalse(model.training)
        for name, value in model.state_dict().items():
            self.assertTrue(torch.equal(value, checkpoint["model_state_dict"][name]))

    def test_evaluation_ranks_cues_with_a_task1_model_when_given_one(self):
        loader = DataLoader([tiny_graph(0), tiny_graph(1)], batch_size=2)
        criterion = torch.nn.BCEWithLogitsLoss()
        torch.manual_seed(0)
        alone = evaluate_links(LinkScorer(hidden_dim=8), loader, criterion, "cpu")
        torch.manual_seed(0)
        both = evaluate_links(LinkScorer(hidden_dim=8), loader, criterion, "cpu",
                              node_model=MemorySAGE(hidden_dim=8))
        self.assertNotIn("cues_with_task1", alone)
        self.assertNotIn("end_to_end", alone)
        self.assertEqual(both["cues"], alone["cues"])
        self.assertEqual(both["cues_with_task1"]["all"]["hard"], alone["cues"]["all"]["hard"])
        self.assertEqual(both["end_to_end"]["all"]["eligible"],
                         alone["cues"]["all"]["with_valid_cue"])

    def test_empty_splits_are_rejected(self):
        with tempfile.TemporaryDirectory() as folder, self.assertRaises(ValueError):
            fit_links(LinkScorer(), [], [tiny_graph(0)], os.path.join(folder, "m.pt"))


if __name__ == "__main__":
    unittest.main()
