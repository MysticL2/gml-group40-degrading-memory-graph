"""Tests for the executable GCN experiment helpers."""

import json
import os
import sys
import unittest

import torch
from torch_geometric.data import Data

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from gcn_model import MemoryGCN
from run_gcn import (
    evaluate_test_graphs,
    graph_seeds,
    parse_args,
    resolve_device,
    summarise_scores,
)


def make_test_graph(seed, severity="medium"):
    data = Data(
        x=torch.tensor(
            [[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]], dtype=torch.float32
        ),
        edge_index=torch.tensor(
            [[0, 1, 1, 2], [1, 0, 2, 1]], dtype=torch.long
        ),
        y=torch.tensor([0, 1, 2], dtype=torch.long),
        revealed=torch.tensor([True, False, False]),
        seed=torch.tensor([seed]),
    )
    data.severity = severity
    return data


class RunGCNTests(unittest.TestCase):
    def test_defaults(self):
        args = parse_args([])
        self.assertEqual(args.runs, 50)
        self.assertEqual(args.epochs, 300)
        self.assertFalse(args.random_damage)

    def test_cpu_device(self):
        self.assertEqual(resolve_device("cpu"), "cpu")

    def test_seed_extraction(self):
        self.assertEqual(
            graph_seeds([make_test_graph(40), make_test_graph(41)]), [40, 41]
        )

    def test_score_summary(self):
        report = summarise_scores([0.2, 0.4, 0.6])
        self.assertAlmostEqual(report["mean"], 0.4)
        self.assertAlmostEqual(report["std"], 0.2)
        json.dumps(report)

    def test_test_evaluation_reports_each_run(self):
        torch.manual_seed(0)
        graphs = [make_test_graph(40), make_test_graph(41)]
        model = MemoryGCN(input_dim=2, hidden_dim=4, dropout=0.0)
        criterion = torch.nn.CrossEntropyLoss()

        result = evaluate_test_graphs(
            model,
            graphs,
            criterion,
            batch_size=2,
            device="cpu",
        )

        self.assertEqual(result["pooled"]["metrics"]["all"]["n"], 6)
        self.assertEqual([entry["seed"] for entry in result["per_run"]], [40, 41])
        self.assertEqual(
            [entry["severity"] for entry in result["per_run"]],
            ["medium", "medium"],
        )
        self.assertEqual(
            len(result["unrevealed_macro_f1_across_runs"]["values"]), 2
        )
        json.dumps(result)


if __name__ == "__main__":
    unittest.main()
