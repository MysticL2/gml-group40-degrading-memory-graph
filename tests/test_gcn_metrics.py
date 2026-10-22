"""Tests for GCN node-classification metrics."""

import json
import os
import sys
import unittest

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from gcn_metrics import (
    classification_metrics,
    evaluate_logits,
    evaluate_predictions,
    primary_score,
)


class GCNMetricsTests(unittest.TestCase):
    def test_perfect_predictions(self):
        truth = torch.tensor([0, 0, 1, 1, 2, 2])
        report = classification_metrics(truth, truth)

        self.assertEqual(report["n"], 6)
        self.assertEqual(report["accuracy"], 1.0)
        self.assertEqual(report["balanced_accuracy"], 1.0)
        self.assertEqual(report["macro_f1"], 1.0)
        self.assertEqual(report["confusion_matrix"], [[2, 0, 0], [0, 2, 0], [0, 0, 2]])

    def test_known_imperfect_predictions(self):
        truth = torch.tensor([0, 0, 1, 1, 2, 2])
        prediction = torch.tensor([0, 1, 1, 1, 0, 2])
        report = classification_metrics(truth, prediction)

        self.assertAlmostEqual(report["accuracy"], 4 / 6)
        self.assertAlmostEqual(report["balanced_accuracy"], (0.5 + 1.0 + 0.5) / 3)
        self.assertEqual(report["per_class"]["hard"]["support"], 2)
        self.assertEqual(report["confusion_matrix"], [[1, 1, 0], [0, 2, 0], [1, 0, 1]])

    def test_revealed_and_unrevealed_are_separate(self):
        truth = torch.tensor([0, 1, 2, 0])
        prediction = torch.tensor([0, 2, 2, 0])
        revealed = torch.tensor([True, True, False, False])
        report = evaluate_predictions(truth, prediction, revealed)

        self.assertEqual(report["all"]["n"], 4)
        self.assertEqual(report["revealed"]["n"], 2)
        self.assertEqual(report["unrevealed"]["n"], 2)
        self.assertEqual(report["unrevealed"]["accuracy"], 1.0)
        self.assertEqual(primary_score(report), report["unrevealed"]["macro_f1"])

    def test_logits_use_highest_scoring_class(self):
        logits = torch.tensor([[3.0, 1.0, 0.0], [0.0, 2.0, 1.0], [0.0, 1.0, 4.0]])
        truth = torch.tensor([0, 1, 2])
        revealed = torch.tensor([True, False, False])
        report = evaluate_logits(logits, truth, revealed)
        self.assertEqual(report["all"]["accuracy"], 1.0)

    def test_empty_subset_is_explicit(self):
        report = evaluate_predictions(
            torch.tensor([0, 1]),
            torch.tensor([0, 1]),
            torch.tensor([False, False]),
        )
        self.assertEqual(report["revealed"]["n"], 0)
        self.assertIsNone(report["revealed"]["macro_f1"])
        self.assertEqual(report["revealed"]["confusion_matrix"], [[0, 0, 0]] * 3)

    def test_report_is_json_serializable(self):
        report = evaluate_predictions(
            torch.tensor([0, 1, 2]),
            torch.tensor([0, 1, 2]),
            torch.tensor([True, False, False]),
        )
        json.dumps(report)

    def test_shape_mismatch_is_rejected(self):
        with self.assertRaises(ValueError):
            evaluate_predictions(
                torch.tensor([0, 1]),
                torch.tensor([0]),
                torch.tensor([True, False]),
            )

    def test_invalid_logits_shape_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "logits"):
            evaluate_logits(
                torch.zeros(4, 2),
                torch.zeros(4, dtype=torch.long),
                torch.zeros(4, dtype=torch.bool),
            )


if __name__ == "__main__":
    unittest.main()
