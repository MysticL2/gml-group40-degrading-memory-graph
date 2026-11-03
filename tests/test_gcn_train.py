"""Tests for GCN training, validation, checkpointing, and early stopping."""

import os
import sys
import tempfile
import unittest

import torch
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from gcn_model import MemoryGCN
from gcn_train import (
    TrainingConfig,
    class_weights,
    evaluate_loader,
    fit,
    train_epoch,
)


def small_graph(offset=0.0):
    x = torch.tensor(
        [
            [1.0 + offset, 0.0, 0.0, 1.0],
            [0.0, 1.0 + offset, 0.0, 0.0],
            [0.0, 0.0, 1.0 + offset, 0.0],
            [1.0, 1.0, offset, 0.0],
            [0.0, 1.0, 1.0, offset],
            [1.0, 0.0, 1.0, offset],
        ],
        dtype=torch.float32,
    )
    edge_index = torch.tensor(
        [[0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 0],
         [1, 0, 2, 1, 3, 2, 4, 3, 5, 4, 0, 5]],
        dtype=torch.long,
    )
    return Data(
        x=x,
        edge_index=edge_index,
        y=torch.tensor([0, 0, 1, 1, 2, 2], dtype=torch.long),
        revealed=torch.tensor([True, False, True, False, True, False]),
    )


class GCNTrainingTests(unittest.TestCase):
    def test_class_weights_use_inverse_training_frequency(self):
        graph = small_graph()
        graph.y = torch.tensor([0, 0, 0, 1, 1, 2])
        weights = class_weights([graph])
        expected = torch.tensor([6 / 9, 1.0, 2.0])
        self.assertTrue(torch.allclose(weights, expected))

    def test_train_epoch_updates_parameters(self):
        torch.manual_seed(0)
        model = MemoryGCN(input_dim=4, hidden_dim=8, dropout=0.0)
        loader = DataLoader([small_graph()], batch_size=1)
        optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
        criterion = torch.nn.CrossEntropyLoss()
        before = [parameter.detach().clone() for parameter in model.parameters()]

        loss = train_epoch(model, loader, optimizer, criterion, torch.device("cpu"))

        self.assertGreater(loss, 0)
        self.assertTrue(any(
            not torch.equal(old, new.detach())
            for old, new in zip(before, model.parameters())
        ))

    def test_evaluate_loader_returns_all_subsets(self):
        model = MemoryGCN(input_dim=4, hidden_dim=8, dropout=0.0)
        loader = DataLoader([small_graph()], batch_size=1)
        result = evaluate_loader(
            model,
            loader,
            torch.nn.CrossEntropyLoss(),
            torch.device("cpu"),
        )

        self.assertGreater(result["loss"], 0)
        self.assertEqual(result["metrics"]["all"]["n"], 6)
        self.assertEqual(result["metrics"]["revealed"]["n"], 3)
        self.assertEqual(result["metrics"]["unrevealed"]["n"], 3)

    def test_fit_saves_and_restores_best_checkpoint(self):
        torch.manual_seed(0)
        model = MemoryGCN(input_dim=4, hidden_dim=8, dropout=0.0)
        training = [small_graph(0.0), small_graph(0.1)]
        validation = [small_graph(0.2)]
        config = TrainingConfig(
            max_epochs=8,
            batch_size=1,
            learning_rate=0.01,
            patience=2,
            seed=0,
        )

        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "best.pt")
            result = fit(model, training, validation, path, config=config)
            checkpoint = torch.load(path, map_location="cpu", weights_only=False)

            self.assertTrue(os.path.exists(path))
            self.assertEqual(result["best_epoch"], checkpoint["epoch"])
            self.assertEqual(
                result["best_validation_score"], checkpoint["validation_score"]
            )
            self.assertLessEqual(result["epochs_ran"], config.max_epochs)
            self.assertFalse(model.training)
            for name, value in model.state_dict().items():
                self.assertTrue(torch.equal(value, checkpoint["model_state_dict"][name]))

    def test_empty_splits_are_rejected(self):
        model = MemoryGCN(input_dim=4, hidden_dim=8)
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "best.pt")
            with self.assertRaises(ValueError):
                fit(model, [], [small_graph()], path)
            with self.assertRaises(ValueError):
                fit(model, [small_graph()], [], path)


if __name__ == "__main__":
    unittest.main()
