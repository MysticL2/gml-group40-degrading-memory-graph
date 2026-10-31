"""Tests for the task 2 experiment runner."""

import csv
import os
import sys
import tempfile
import unittest

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from gcn_model import MemorySAGE
from link_model import LinkScorer
from run_gcn import append_rows
from run_links import RESULT_COLUMNS, evaluate_test_links, parse_args, result_row
from test_link_train import tiny_graph


class RunLinksTests(unittest.TestCase):
    def test_defaults(self):
        args = parse_args([])
        self.assertEqual((args.leak, args.blocks, args.runs), (0.3, 5, 50))
        self.assertEqual(args.results, "results/task_b.csv")
        self.assertFalse(args.random_damage)

    def test_result_row_fills_every_column(self):
        graphs = [tiny_graph(0), tiny_graph(1)]
        graphs[0].severity, graphs[1].severity = "mild", "severe"
        torch.manual_seed(0)
        testing = evaluate_test_links(
            LinkScorer(hidden_dim=8), graphs, torch.nn.BCEWithLogitsLoss(), batch_size=2,
            device="cpu", node_model=MemorySAGE(hidden_dim=8),
        )
        self.assertEqual(list(testing["by_severity"]), ["mild", "severe"])
        block = {
            "first_seed": 2000,
            "training": {"best_epoch": 3, "best_validation_score": 0.8},
            "test": testing,
        }
        row = result_row(parse_args(["--leak", "0.6"]), block, "2026-10-30", "abc")
        self.assertEqual(tuple(row), RESULT_COLUMNS)
        self.assertEqual((row["leak"], row["first_seed"], row["model"]), (0.6, 2000, "sage_links"))
        # medium is not among these test graphs, so it has no score
        self.assertIsNone(row["unobserved_roc_auc_medium"])
        self.assertIsNotNone(row["all_hit_at_1_with_task1"])
        self.assertIsNotNone(row["all_end_to_end_coverage"])

    def test_task_2_rows_go_under_their_own_header(self):
        row = {column: 1 for column in RESULT_COLUMNS}
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "task_b.csv")
            append_rows(path, [row], columns=RESULT_COLUMNS)
            append_rows(path, [row], columns=RESULT_COLUMNS)
            with open(path, newline="", encoding="utf-8") as stream:
                lines = list(csv.reader(stream))
        self.assertEqual(tuple(lines[0]), RESULT_COLUMNS)
        self.assertEqual(len(lines), 3)


if __name__ == "__main__":
    unittest.main()
