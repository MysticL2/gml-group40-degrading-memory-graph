"""Tests for the executable GCN experiment helpers."""

import csv
import json
import os
import sys
import tempfile
import unittest

import torch
from torch_geometric.data import Data

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from gcn_model import MemoryGCN
from run_gcn import (
    RESULT_COLUMNS,
    append_rows,
    evaluate_test_graphs,
    graph_seeds,
    parse_args,
    resolve_device,
    result_row,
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
        self.assertEqual(args.leak, 0.3)
        self.assertEqual(args.blocks, 5)
        self.assertEqual(args.block_step, 1000)
        self.assertEqual(args.results, "results/task_a.csv")
        self.assertEqual(args.model, "gcn")
        self.assertEqual(parse_args(["--model", "sage"]).model, "sage")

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
        self.assertEqual(list(result["by_severity"]), ["medium"])
        json.dumps(result)

    def test_severities_are_scored_separately(self):
        graphs = [make_test_graph(40, "mild"), make_test_graph(40, "severe")]
        model = MemoryGCN(input_dim=2, hidden_dim=4, dropout=0.0)
        result = evaluate_test_graphs(
            model, graphs, torch.nn.CrossEntropyLoss(), batch_size=2, device="cpu"
        )
        self.assertEqual(list(result["by_severity"]), ["mild", "severe"])
        self.assertEqual(result["by_severity"]["mild"]["metrics"]["all"]["n"], 3)

    def test_result_row_fills_every_column(self):
        torch.manual_seed(0)
        model = MemoryGCN(input_dim=2, hidden_dim=4, dropout=0.0)
        testing = evaluate_test_graphs(
            model,
            [make_test_graph(40, "mild"), make_test_graph(41, "medium")],
            torch.nn.CrossEntropyLoss(),
            batch_size=2,
            device="cpu",
        )
        block = {
            "first_seed": 1000,
            "training": {"best_epoch": 7, "best_validation_score": 0.5},
            "test": testing,
        }
        row = result_row(parse_args(["--leak", "0.6"]), block, "2026-10-30", "abc")
        self.assertEqual(tuple(row), RESULT_COLUMNS)
        self.assertEqual((row["leak"], row["first_seed"], row["damage"]), (0.6, 1000, "age"))
        self.assertEqual(row["model"], "gcn")
        # severe is not among these test graphs, so it has no score
        self.assertIsNone(row["unobserved_macro_f1_severe"])

    def test_results_are_appended_under_one_header(self):
        row = {column: 1 for column in RESULT_COLUMNS}
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "results", "task_a.csv")
            append_rows(path, [row])
            append_rows(path, [row, row])
            with open(path, newline="", encoding="utf-8") as stream:
                lines = list(csv.reader(stream))
            self.assertEqual(tuple(lines[0]), RESULT_COLUMNS)
            self.assertEqual(len(lines), 4)

    def test_results_with_other_columns_are_not_mixed(self):
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "task_a.csv")
            with open(path, "w", encoding="utf-8") as stream:
                stream.write("model,score\n")
            with self.assertRaises(ValueError):
                append_rows(path, [{column: 1 for column in RESULT_COLUMNS}])


if __name__ == "__main__":
    unittest.main()
