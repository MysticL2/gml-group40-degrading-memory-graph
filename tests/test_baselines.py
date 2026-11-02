"""Tests for the baselines of both tasks.

Run from the main folder:
python -m unittest discover tests
"""
import os
import sys
import unittest

# Let Python find the modules in src/, since the tests live in tests/
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import numpy as np
import torch
from torch_geometric.data import Data

from baselines_task1 import (AGE_COLUMN, fit_label_propagation, fit_lookup, fit_majority,
                             fit_recency, macro_f1, ordered_rule, without_links)
from baselines_task2 import (fit_busiest_neighbour, fit_old_ends, fit_strongest_healthy_link,
                             link_features)
from gcn_data import (CUED_RECALL_COLUMN, EMBEDDING_DIM, FREE_RECALL_COLUMN, NO_RECALL_COLUMN,
                      NUM_NODE_FEATURES, REVEALED_COLUMN)


def patient(labels, ages=None, links=((0, 1), (1, 2), (2, 3))):
    """A small patient in a line of memories, with the given label ids and ages and no tries."""
    x = torch.zeros((len(labels), NUM_NODE_FEATURES))
    if ages is not None:
        x[:, AGE_COLUMN] = torch.tensor(ages, dtype=torch.float32)
    edges = [link for pair in links for link in (pair, pair[::-1])]

    return Data(x=x, edge_index=torch.tensor(edges).t(), y=torch.tensor(labels),
                revealed=torch.zeros(len(labels), dtype=torch.bool))


class TestBaselinesTask1(unittest.TestCase):
    def test_cut_points_recover_a_clean_split_in_either_direction(self):
        """Two cut points find three clean groups, whether higher or lower values mean worse."""
        values = np.array([1, 2, 3, 10, 11, 12, 20, 21, 22])
        labels = np.array([0] * 3 + [1] * 3 + [2] * 3)
        self.assertEqual(ordered_rule(values, labels)(values).tolist(), labels.tolist())
        self.assertEqual(ordered_rule(-values, labels)(-values).tolist(), labels.tolist())

    def test_macro_f1_is_one_for_a_perfect_guess(self):
        """Macro F1 is 1 when every label is right."""
        labels = np.array([0, 1, 2])
        self.assertEqual(macro_f1(labels, labels), 1.0)

    def test_majority_and_recency_fit_on_the_training_patients(self):
        """Majority gives every memory the most common label, recency splits the memories by age."""
        train = [patient([0, 0, 1, 2], ages=[0.1, 0.2, 0.6, 0.9])]
        self.assertEqual(fit_majority(train, [])(train[0]).tolist(), [0, 0, 0, 0])
        self.assertEqual(fit_recency(train, [])(train[0]).tolist(), [0, 0, 1, 2])

    def test_lookup_gives_each_memory_its_usual_label(self):
        """Lookup gives each memory its most common label over the training patients."""
        train = [patient([0, 1, 2, 2]), patient([0, 1, 2, 0]), patient([1, 1, 2, 0])]
        self.assertEqual(fit_lookup(train, [])(train[0]).tolist(), [0, 1, 2, 0])

    def test_label_propagation_spreads_the_tries_of_asked_memories(self):
        """Asked memories keep the label of their tries, a tie goes to hard to reach, and an unasked
        memory takes the label of its closest asked neighbour."""
        # Memory 0 came back freely in all tries, memory 2 half freely and half cued, memory 3 never
        graph = patient([0, 0, 1, 2])
        graph.x[0, FREE_RECALL_COLUMN] = 1
        graph.x[2, [FREE_RECALL_COLUMN, CUED_RECALL_COLUMN]] = 0.5
        graph.x[3, NO_RECALL_COLUMN] = 1
        graph.x[[0, 2, 3], REVEALED_COLUMN] = 1

        predicted = fit_label_propagation([graph], [], alpha=0.5)(graph)
        self.assertEqual(predicted.tolist(), [0, 0, 1, 2])

    def test_removing_links_leaves_the_original_patient_alone(self):
        """Removing the links works on a copy, so the patient keeps its links."""
        graph = patient([0, 1, 2, 2])
        copy = without_links([graph])[0]
        self.assertEqual(copy.edge_index.shape[1], 0)
        self.assertEqual(graph.edge_index.shape[1], 6)


class TestBaselinesTask2(unittest.TestCase):
    def test_link_baselines_score_every_healthy_link(self):
        """Every link baseline gives each link one score, and the link features have one row per
        link."""
        # Links 0-1, 1-2 and 2-3, memory 0 is the oldest and the middle link has the busiest ends
        graph = patient([0, 1, 1, 2], ages=[0.1, 0.5, 0.6, 0.9])
        graph.link_index = torch.tensor([[0, 1, 2], [1, 2, 3]])
        graph.link_attr = torch.tensor([[1, 0, 0, 1, 0, 0], [1, 1, 0, 1, .5, 0],
                                        [0, 0, 1, 0, 0, .7]], dtype=torch.float32)

        self.assertEqual(fit_old_ends([graph], [])(graph).argmax(), 0)
        self.assertEqual(fit_busiest_neighbour([graph], [])(graph).argmax(), 1)
        self.assertTrue(np.allclose(fit_strongest_healthy_link([graph], [])(graph), [1, 1.5, .7]))

        # Six link features, then the lowest and highest end value of every column after the
        # embedding and of the number of links
        ends = NUM_NODE_FEATURES - EMBEDDING_DIM + 1
        self.assertEqual(link_features(graph).shape, (3, 6 + 2 * ends))


if __name__ == "__main__":
    unittest.main()
