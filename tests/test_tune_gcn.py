"""Tests for the task 1 tuning script."""

import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from run_gcn import parse_args as run_gcn_args
from tune_gcn import GRID, RESULT_COLUMNS, parse_args, settings_grid


class TuneGCNTests(unittest.TestCase):
    def test_every_combination_is_tried_once(self):
        grid = settings_grid()
        self.assertEqual(len(grid), 16)
        self.assertEqual(len({tuple(settings.values()) for settings in grid}), 16)

    def test_the_current_defaults_are_in_the_grid(self):
        # so the tuning also re-scores the setting the reported results use
        defaults = run_gcn_args([])
        current = {name: getattr(defaults, name) for name in GRID}
        self.assertIn(current, settings_grid())

    def test_rows_record_the_setting_and_only_validation_scores(self):
        for name in GRID:
            self.assertIn(name, RESULT_COLUMNS)
        scores = [column for column in RESULT_COLUMNS if column.startswith(("val_", "test_"))]
        self.assertTrue(scores)
        self.assertTrue(all(column.startswith("val_") for column in scores))

    def test_defaults(self):
        args = parse_args([])
        self.assertEqual((args.model, args.leak, args.blocks), ("sage", 0.3, 5))
        self.assertEqual(args.results, "results/tuning_task1.csv")


if __name__ == "__main__":
    unittest.main()
