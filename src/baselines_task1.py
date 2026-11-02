"""Baselines for task 1, which labels every memory of a patient as accessible, hard to reach or
lost.

They use the same simulated patients, inputs and scores as run_gcn.py, so they sit next to the GCN
and GraphSAGE in results/task_a.csv.

Input:
- The healthy graph of Calvin's memories and links, the same for every patient.
- The 395 features of every memory, its text embedding, route, age, mentions and whether it was
  retold, and for the asked memories (1 in 5) the share of 5 recall tries that came back freely,
  with a cue or not at all.
Output:
- One label per memory, scored with macro F1 on the memories that were not asked.
Hidden from the model:
- The damaged graph, the damage of every memory and which links broke.
- The true labels, only used to fit on the training patients and to score.
- The simulator's own link weights, which memories tell the same story and the severity.
Models:
- Majority label, the most common training label for every memory.
- Recency, two cut points on a memory's age.
- Degree, two cut points on its number of links.
- Lookup, each memory's most common label over the training patients. Every patient shares
  Calvin's graph, so this shows how far remembering which memories tend to get lost goes.
- Label propagation, which spreads the labels of the asked memories' tries along the patient's
  links (Zhou et al.). It needs no training.
- Logistic regression and a random forest on a memory's own features, without the links.
- GraphSAGE without links, the same network as run_gcn.py --model sage with every link removed.
- Logistic regression on a memory's own features next to the mean of its neighbours' features, a
  linear model that does see the links.
Hyperparameters:
- GRIDS has 16 settings per tuned model, the same budget tune_gcn.py gives GraphSAGE.
- SETTINGS holds the best of them on the validation patients at leak 0.3, picked with
  `python analysis/experiments.py tune` and reused at leak 0.6 and for random damage.

Every baseline is a fit function that takes the training and validation patients and returns a
predict function, which gives one label id per memory of a patient (in the order of graph.y).
"""
import copy

import numpy as np
import torch
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from gcn_data import (CUED_RECALL_COLUMN, EMBEDDING_DIM, FREE_RECALL_COLUMN, NO_RECALL_COLUMN,
                      NUM_NODE_FEATURES, REVEALED_COLUMN, ROUTE_TYPES, TARGET_LABELS, TARGET_TO_ID)
from gcn_model import MemorySAGE
from gcn_train import TrainingConfig, fit, set_random_seed

# The age column, right after the text embedding and the route one-hot
AGE_COLUMN = EMBEDDING_DIM + len(ROUTE_TYPES)

# The label id of hard to reach, which a tie between try outcomes goes to
HARD = TARGET_TO_ID["hard"]

# At most this many candidate cut points (quantiles) when a feature has more distinct values
MAX_CUTS = 60

# The best setting of every tuned model on the validation patients at leak 0.3
SETTINGS = {
    "label propagation": {"alpha": 0.1},
    "logistic regression": {"c": 341.454887},
    "random forest": {"trees": 300, "max_depth": 20, "min_leaf": 5},
    "logistic regression neighbours": {"c": 0.021544},
    "sage no links": {"hidden_dim": 64, "dropout": 0.2, "learning_rate": 3e-3,
                      "weight_decay": 5e-4},
}

# The 16 settings tried per tuned model
GRIDS = {
    "label propagation": {"alpha": (0.01, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.85, 0.9,
                                    0.93, 0.95, 0.97, 0.99)},
    "logistic regression": {"c": tuple(np.logspace(-4, 3, 16).round(6))},
    "random forest": {"trees": (100, 300), "max_depth": (None, 20, 10, 5), "min_leaf": (1, 5)},
    "logistic regression neighbours": {"c": tuple(np.logspace(-4, 3, 16).round(6))},
    "sage no links": {"hidden_dim": (64, 128), "dropout": (0.2, 0.5), "learning_rate": (1e-3, 3e-3),
                      "weight_decay": (5e-4, 5e-3)},
}


def macro_f1(true, predicted):
    """The mean F1 over the three labels, like gcn_metrics.py. Per label
    F1 = 2 TP / (2 TP + FP + FN), and a label that occurs in neither counts as 0."""
    scores = []

    # Count the hits and the misses either way for every label
    for label in range(len(TARGET_LABELS)):
        true_positive = np.sum((true == label) & (predicted == label))
        wrong = np.sum((true == label) != (predicted == label))
        scores.append(2 * true_positive / (2 * true_positive + wrong) if true_positive else 0.0)

    return float(np.mean(scores))


def ordered_rule(values, labels):
    """Fits two cut points on a feature: below the first is accessible, between the two hard and
    above the second lost. Tries both directions and every pair of cut points between the values,
    and keeps the one with the best macro F1 on the training memories. Returns the rule, a function
    from an array of values to an array of label ids."""
    labels = np.asarray(labels)
    best_f1, best_rule = -1.0, None

    # Try the rule with higher values meaning worse, then with lower values meaning worse
    for direction in (1, -1):
        signed = direction * np.asarray(values, dtype=float)

        # Put candidate cut points halfway between neighbouring values, plus one below and above all
        distinct = np.unique(signed)
        if len(distinct) > MAX_CUTS:
            distinct = np.unique(np.quantile(signed, np.linspace(0, 1, MAX_CUTS)))
        halfway = (distinct[:-1] + distinct[1:]) / 2
        cuts = np.concatenate([[distinct[0] - 1], halfway, [distinct[-1] + 1]])

        # Score every pair of cut points where the first is at most the second
        for first in cuts:
            for second in cuts[cuts >= first]:
                predicted = (signed >= first).astype(int) + (signed >= second)
                f1 = macro_f1(labels, predicted)
                if f1 > best_f1:
                    best_f1, best_rule = f1, (direction, first, second)

    direction, first, second = best_rule
    return lambda new_values: ((direction * new_values >= first).astype(int)
                               + (direction * new_values >= second))


def stack(graphs, column):
    """One graph attribute of every graph, stacked into one numpy array."""
    return torch.cat([getattr(graph, column) for graph in graphs]).numpy()


def degrees(graph):
    """The number of links of every memory of a graph, as a numpy array."""
    return np.bincount(graph.edge_index[0].numpy(), minlength=graph.num_nodes)


def neighbour_means(graph):
    """Every memory's own features next to the mean features of its neighbours (zeros without
    neighbours), as a numpy array with one row per memory."""
    sources, targets = graph.edge_index.numpy()

    # Add up the neighbours' features per memory, then divide by the number of neighbours
    totals = np.zeros_like(graph.x.numpy())
    np.add.at(totals, sources, graph.x.numpy()[targets])
    means = totals / np.maximum(degrees(graph), 1)[:, None]

    return np.hstack([graph.x.numpy(), means])


def fit_majority(train, val):
    most_common = np.bincount(stack(train, "y")).argmax()
    return lambda graph: np.full(graph.num_nodes, most_common)


def fit_recency(train, val):
    rule = ordered_rule(stack(train, "x")[:, AGE_COLUMN], stack(train, "y"))
    return lambda graph: rule(graph.x[:, AGE_COLUMN].numpy())


def fit_degree(train, val):
    rule = ordered_rule(np.concatenate([degrees(graph) for graph in train]), stack(train, "y"))
    return lambda graph: rule(degrees(graph))


def fit_lookup(train, val):
    # Count how often each memory got each label, every patient has the same memories in the same
    # order
    counts = np.zeros((train[0].num_nodes, len(TARGET_LABELS)), dtype=int)
    for graph in train:
        np.add.at(counts, (np.arange(graph.num_nodes), graph.y.numpy()), 1)
    usual_label = counts.argmax(axis=1)

    return lambda graph: usual_label


def fit_label_propagation(train, val, alpha):
    fallback = np.bincount(stack(train, "y")).argmax()

    def predict(graph):
        """Spreads the asked memories' labels as F = (I - alpha S)^-1 Y with S = D^-1/2 A D^-1/2.
        An asked memory's label is the most common outcome of its tries (a tie goes to hard), and
        a memory the labels cannot reach gets the most common training label."""
        x = graph.x.numpy()
        asked = x[:, REVEALED_COLUMN] == 1

        # Turn the tries into labels, free is accessible, cued is hard and none is lost
        tries = x[:, [FREE_RECALL_COLUMN, CUED_RECALL_COLUMN, NO_RECALL_COLUMN]]
        tied = (tries == tries.max(axis=1, keepdims=True)).sum(axis=1) > 1
        known = np.zeros_like(tries)
        known[asked, np.where(tied, HARD, tries.argmax(axis=1))[asked]] = 1

        # Scale the links by one over the square root of the degree at both ends
        links = np.zeros((graph.num_nodes, graph.num_nodes))
        links[tuple(graph.edge_index.numpy())] = 1
        scale = 1 / np.sqrt(np.maximum(links.sum(axis=1), 1))
        normalised = scale[:, None] * links * scale[None, :]

        spread = np.linalg.solve(np.eye(graph.num_nodes) - alpha * normalised, known)
        return np.where(spread.max(axis=1) > 0, spread.argmax(axis=1), fallback)

    return predict


def fit_logistic_regression(train, val, c, features=lambda graph: graph.x.numpy()):
    """Logistic regression with each label weighted by how rare it is, like the loss of the graph
    models. features gives the input rows of a graph."""
    scaler = StandardScaler().fit(np.vstack([features(graph) for graph in train]))
    model = LogisticRegression(C=c, class_weight="balanced", max_iter=2000)
    model.fit(scaler.transform(np.vstack([features(graph) for graph in train])), stack(train, "y"))

    return lambda graph: model.predict(scaler.transform(features(graph)))


def fit_logistic_regression_neighbours(train, val, c):
    return fit_logistic_regression(train, val, c, features=neighbour_means)


def fit_random_forest(train, val, trees, max_depth, min_leaf):
    model = RandomForestClassifier(n_estimators=trees, max_depth=max_depth,
                                   min_samples_leaf=min_leaf, class_weight="balanced",
                                   n_jobs=-1, random_state=0)
    model.fit(stack(train, "x"), stack(train, "y"))

    return lambda graph: model.predict(graph.x.numpy())


def without_links(graphs):
    """Copies of the graphs with every link removed."""
    copies = []

    # Copy every graph and give the copy an empty link list
    for graph in graphs:
        graph = copy.copy(graph)
        graph.edge_index = torch.empty((2, 0), dtype=torch.long)
        copies.append(graph)

    return copies


def fit_sage_no_links(train, val, hidden_dim, dropout, learning_rate, weight_decay,
                      checkpoint="outputs/baselines/sage_no_links.pt"):
    """GraphSAGE from gcn_model.py trained like run_gcn.py, with early stopping on the validation
    patients, but on graphs without links."""
    set_random_seed(0)
    model = MemorySAGE(input_dim=NUM_NODE_FEATURES, hidden_dim=hidden_dim, dropout=dropout)
    config = TrainingConfig(learning_rate=learning_rate, weight_decay=weight_decay)
    fit(model, without_links(train), without_links(val), checkpoint, config=config)

    def predict(graph):
        no_links = torch.empty((2, 0), dtype=torch.long)
        with torch.no_grad():
            return model(graph.x, no_links).argmax(dim=1).numpy()

    return predict


# Every baseline from the least to the most information, the tuned ones take their SETTINGS as
# keyword arguments
BASELINES = {
    "majority": fit_majority,
    "recency": fit_recency,
    "degree": fit_degree,
    "lookup": fit_lookup,
    "label propagation": fit_label_propagation,
    "logistic regression": fit_logistic_regression,
    "random forest": fit_random_forest,
    "sage no links": fit_sage_no_links,
    "logistic regression neighbours": fit_logistic_regression_neighbours,
}
