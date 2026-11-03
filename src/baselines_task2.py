"""Baselines for task 2, which asks which links of a patient still work, to pick a cue for every
hard to reach memory.

They use the same simulated patients, inputs and scores as run_links.py, so they sit next to the
link model in results/task_b.csv.

Input:
- Everything task 1 gets, the healthy graph and the 395 features of every memory.
- The 6 features of every healthy link, whether it is a conversation, term or topic link and the
  weight of each of those types.
Output:
- A score per healthy link, higher meaning more likely to still work. Scored with ROC-AUC on the
  links where neither end was asked, and with hit@1, how often the top-scored link of a hard to
  reach memory leads to a memory closer to recall.
Hidden from the model:
- The damaged graph, the damage of every memory and which links broke.
- The true labels and link states, only used to fit on the training patients and to score.
- The simulator's own link weights, which memories tell the same story and the severity.
Models:
- Random link, a random score. The floor for both scores.
- Strongest healthy link, the sum of the link's type weights. The guess a carer would make from the
  healthy map.
- Busiest neighbour, the number of links at both ends, so a hard to reach memory tries its busiest
  neighbour.
- Old ends, minus the sum of both ends' ages. Older memories take less damage, so a link between
  two old memories is more likely to work.
- Logistic regression on the link features next to the lowest and highest value over both ends of
  every memory feature except the text embedding, and of the number of links.
Hyperparameters:
- GRIDS has 16 settings for logistic regression, the same budget tune_links.py gives the link
  model.
- SETTINGS holds the best of them on the validation patients at leak 0.3, picked with
  `python analysis/experiments.py tune --links` and reused at leak 0.6 and for random damage.

Every baseline is a fit function that takes the training and validation patients and returns a
score function, which gives one score per healthy link of a patient (in the order of link_index).
"""
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from baselines_task1 import AGE_COLUMN, degrees, stack
from gcn_data import EMBEDDING_DIM, NUM_NODE_FEATURES

# The memory features a link baseline uses, everything after the text embedding
END_COLUMNS = slice(EMBEDDING_DIM, NUM_NODE_FEATURES)

# The link features after the three type flags, the conversation, term and topic weights
WEIGHT_COLUMNS = slice(3, 6)

# The best setting of logistic regression on the validation patients at leak 0.3
SETTINGS = {
    "logistic regression": {"c": 4.641589},
}

# The 16 settings tried for logistic regression
GRIDS = {
    "logistic regression": {"c": tuple(np.logspace(-4, 3, 16).round(6))},
}


def link_ends(graph):
    """The row numbers of the two memories of every healthy link, as two numpy arrays."""
    return graph.link_index.numpy()


def fit_random_link(train, val):
    generator = np.random.default_rng(0)

    # Give every link a random score between 0 and 1
    return lambda graph: generator.random(graph.link_index.shape[1])


def fit_busiest_neighbour(train, val):
    def score(graph):
        # Add up the number of links at both ends of every link
        links = degrees(graph)
        first, second = link_ends(graph)

        return (links[first] + links[second]).astype(float)

    return score


def fit_strongest_healthy_link(train, val):
    # Add up the conversation, term and topic weights of every link
    return lambda graph: graph.link_attr[:, WEIGHT_COLUMNS].sum(dim=1).numpy()


def fit_old_ends(train, val):
    def score(graph):
        # Add up the ages of both ends, minus so that older ends score higher
        age = graph.x[:, AGE_COLUMN].numpy()
        first, second = link_ends(graph)

        return -(age[first] + age[second])

    return score


def link_features(graph):
    """The six link features next to the lowest and highest value over both ends of each memory
    feature after the text embedding and of the number of links. One row per healthy link."""
    ends = np.hstack([graph.x[:, END_COLUMNS].numpy(), degrees(graph)[:, None]])
    first, second = link_ends(graph)

    return np.hstack([graph.link_attr.numpy(), np.minimum(ends[first], ends[second]),
                      np.maximum(ends[first], ends[second])])


def fit_logistic_regression(train, val, c):
    """Logistic regression with working and broken links weighted equally, like the loss of the link
    model."""
    features = np.vstack([link_features(graph) for graph in train])
    scaler = StandardScaler().fit(features)
    model = LogisticRegression(C=c, class_weight="balanced", max_iter=2000)
    model.fit(scaler.transform(features), stack(train, "link_y"))

    # Score every link with its chance of still working
    return lambda graph: model.predict_proba(scaler.transform(link_features(graph)))[:, 1]


# Every baseline from the least to the most information, logistic regression takes its SETTINGS as
# keyword arguments
BASELINES = {
    "random link": fit_random_link,
    "strongest healthy link": fit_strongest_healthy_link,
    "busiest neighbour": fit_busiest_neighbour,
    "old ends": fit_old_ends,
    "logistic regression": fit_logistic_regression,
}
