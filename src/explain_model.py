"""Explainability step 2: what the task 1 GraphSAGE relies on, from GNNExplainer (Ying et al.).

For one memory, GNNExplainer learns a score from 0 to 1 for every link the model can see (its own
links and its neighbours') and for every input number of every memory. It looks for the smallest
part of the patient that still gives the model's answer, so a high score means the model needs it.
It explains the model's own prediction, not the true label, and never sees the simulator.

Step 3 scores these against the answer key of src/explain_truth.py (decisive links, and the
simulator's rules for the features).

Usage example:
    explainer = make_explainer(model)
    record = explain_memory(explainer, data, row=43, explainer_seed=0)
    link_scores(record["edge_mask"])    # one score per link, in the order of links(data)
"""
from pathlib import Path

import numpy as np
import torch
from torch_geometric.explain import Explainer, GNNExplainer

from gcn_data import EMBEDDING_DIM, NUM_NODE_FEATURES, ROUTE_TYPES
from gcn_model import MemorySAGE
from gcn_train import TrainingConfig, fit, set_random_seed

# The tuned task 1 GraphSAGE settings (results/tuning_task1.csv), the same as run_gcn.py --model sage
SAGE_SETTINGS = {"hidden_dim": 128, "dropout": 0.2, "learning_rate": 3e-3, "weight_decay": 5e-4}

# The model's input numbers in groups, as (first column, last column + 1), like gcn_data.py
ROUTE_START = EMBEDDING_DIM
AGE_COLUMN = ROUTE_START + len(ROUTE_TYPES)
FEATURE_GROUPS = {
    "text": (0, EMBEDDING_DIM),
    "route": (ROUTE_START, AGE_COLUMN),
    "age": (AGE_COLUMN, AGE_COLUMN + 1),
    "mentions": (AGE_COLUMN + 1, AGE_COLUMN + 2),
    "retold": (AGE_COLUMN + 2, AGE_COLUMN + 3),
    "free recall": (AGE_COLUMN + 3, AGE_COLUMN + 4),
    "cued recall": (AGE_COLUMN + 4, AGE_COLUMN + 5),
    "no recall": (AGE_COLUMN + 5, AGE_COLUMN + 6),
    "asked": (AGE_COLUMN + 6, NUM_NODE_FEATURES),
}

# GNNExplainer's training rounds per memory (PyG's default is 100). On 30 memories of block 0 the
# top 3 links two explainer seeds share rose from 32% (100) to 43% (500) and stayed there (1000)
EXPLAINER_EPOCHS = 500

# GNNExplainer's cost per link it keeps (PyG's default is 0.005), the setting that makes it
# pickier. EDGE_SIZES are tried by src/tune_explainer.py on validation patients: 0.05 gave the
# links the model needs most (taking the top 3 off changed 32% of labels, 13% at 0.005)
EDGE_SIZE = 0.05
EDGE_SIZES = (0.005, 0.02, 0.05, 0.2, 0.5)


def load_or_train(splits, checkpoint):
    """The task 1 GraphSAGE from its checkpoint, or trained with train_model when there is none.
    Training is repeatable, so the checkpoint only saves time."""
    if not Path(checkpoint).exists():
        return train_model(splits, checkpoint)[0]
    model = MemorySAGE(input_dim=NUM_NODE_FEATURES, hidden_dim=SAGE_SETTINGS["hidden_dim"],
                       dropout=SAGE_SETTINGS["dropout"])
    model.load_state_dict(torch.load(checkpoint, weights_only=False)["model_state_dict"])

    return model.eval()


def train_model(splits, checkpoint, settings=SAGE_SETTINGS, model_seed=0, device="cpu"):
    """The task 1 GraphSAGE, trained like run_gcn.py --model sage: the seed set before the model
    is built, early stopping on the validation patients. Returns (model, training summary)."""
    set_random_seed(model_seed)
    model = MemorySAGE(input_dim=NUM_NODE_FEATURES, hidden_dim=settings["hidden_dim"],
                       dropout=settings["dropout"])
    config = TrainingConfig(learning_rate=settings["learning_rate"],
                            weight_decay=settings["weight_decay"], seed=model_seed)
    training = fit(model, splits["train"], splits["val"], checkpoint, config=config, device=device)

    return model.eval(), training


def make_explainer(model, epochs=EXPLAINER_EPOCHS, edge_size=EDGE_SIZE):
    """GNNExplainer for one memory's predicted label: a score per link (each direction apart) and
    per input number of every memory. A larger edge_size makes it keep fewer links."""
    return Explainer(
        model=model,
        algorithm=GNNExplainer(epochs=epochs, edge_size=edge_size),
        explanation_type="model",
        node_mask_type="attributes",
        edge_mask_type="object",
        model_config={"mode": "multiclass_classification", "task_level": "node",
                      "return_type": "raw"},
    )


def links(data):
    """The healthy links of a patient as (smaller id, larger id), in the order link_scores gives.
    gcn_data.make_edge_index stores every link as two directions next to each other."""
    ids = data.node_id.tolist()
    return [tuple(sorted((ids[a], ids[b]))) for a, b in data.edge_index[:, 0::2].t().tolist()]


def link_scores(edge_mask):
    """One score per link from GNNExplainer's two directions, the higher of the two."""
    return torch.maximum(edge_mask[0::2], edge_mask[1::2])


def reach(data, row):
    """The links the model can see from one memory, as (its own links, its neighbours' links),
    each a list of link positions in the order of links(data)."""
    ends = data.edge_index[:, 0::2].t().tolist()
    neighbours = {b if a == row else a for a, b in ends if row in (a, b)}
    own = [index for index, (a, b) in enumerate(ends) if row in (a, b)]
    further = [index for index, (a, b) in enumerate(ends)
               if row not in (a, b) and (a in neighbours or b in neighbours)]

    return own, further


def ranked(scores, candidates, rng):
    """The candidate links from the highest score to the lowest. Equal scores are put in a random
    order, so ties don't favour links that come first (the older memories)."""
    tie_breaks = rng.random(len(candidates))
    order = sorted(range(len(candidates)),
                   key=lambda i: (-float(scores[candidates[i]]), tie_breaks[i]))

    return [candidates[i] for i in order]


def predict_without(model, data, row, removed):
    """The model's label for one memory when the given links (positions in links(data)) are taken
    off the map, both directions."""
    keep = torch.ones(data.edge_index.shape[1], dtype=torch.bool)
    for index in removed:
        keep[2 * index] = keep[2 * index + 1] = False
    with torch.no_grad():
        return int(model(data.x, data.edge_index[:, keep])[row].argmax())


def necessity(model, data, row, order, k):
    """Whether the model changes its label for a memory when the first k links of order are taken
    off. A link the model needs changes the label when it is taken off."""
    with torch.no_grad():
        before = int(model(data.x, data.edge_index)[row].argmax())

    return predict_without(model, data, row, order[:k]) != before


def group_scores(feature_scores, present=None):
    """The mean score of every group of input numbers, as {group: score}. GNNExplainer scores an
    input by dimming it, so an input that is 0 (the tries of an unasked memory, retold of a memory
    told once, three of the four route columns) always scores 0 and says nothing. With present,
    the input numbers that are not 0, only those count, and a group without any gets None."""
    if present is None:
        present = torch.ones_like(feature_scores, dtype=torch.bool)
    scores = {}

    # Average the scores of the inputs the memory has, in every group
    for name, (start, end) in FEATURE_GROUPS.items():
        kept = feature_scores[start:end][present[start:end]]
        scores[name] = float(kept.mean()) if len(kept) else None

    return scores


def pick_memories(model, data, per_class, rng):
    """Up to per_class unasked memories of each true label that the model gets right, picked at
    random. Returns their rows, sorted."""
    with torch.no_grad():
        predicted = model(data.x, data.edge_index).argmax(dim=1)
    right = (predicted == data.y) & ~data.revealed
    rows = []

    # Pick from every label apart, so rare labels get explained too
    for label in data.y.unique().tolist():
        candidates = torch.nonzero(right & (data.y == label)).flatten().numpy()
        rows.extend(rng.choice(candidates, size=min(per_class, len(candidates)), replace=False))

    return sorted(int(row) for row in rows)


def explain_memory(explainer, data, row, explainer_seed):
    """GNNExplainer's explanation of one memory's predicted label. GNNExplainer starts from random
    scores, so the seed is set first. Returns {"edge_mask": a score per link direction,
    "feature_scores": per input number summed over all memories, "own_feature_scores": per input
    number of the memory itself, "own_present": which of those are not 0, "memory_scores": per
    memory summed over its input numbers}."""
    torch.manual_seed(explainer_seed)
    explanation = explainer(data.x, data.edge_index, index=row)
    node_mask = explanation.node_mask.detach()

    return {
        "edge_mask": explanation.edge_mask.detach(),
        "feature_scores": node_mask.sum(dim=0),
        "own_feature_scores": node_mask[row],
        "own_present": data.x[row] != 0,
        "memory_scores": node_mask.sum(dim=1),
    }


def average_explanations(records):
    """Every explained memory once, with its link scores averaged over the explainer seeds, as
    {(patient seed, severity, row): {"node", "label", "link_scores", "group_scores"}}. group_scores
    are the memory's own input groups (inputs that are not 0), averaged the same way."""
    memories = {}
    for record in records:
        key = (record["seed"], record["severity"], record["row"])
        memory = memories.setdefault(key, {"node": record["node"], "label": record["label"],
                                           "scores": [], "groups": []})
        memory["scores"].append(link_scores(record["edge_mask"]))
        memory["groups"].append(group_scores(record["own_feature_scores"], record["own_present"]))

    # Average over the seeds, a group the memory doesn't have stays None
    for memory in memories.values():
        memory["link_scores"] = torch.stack(memory.pop("scores")).mean(dim=0)
        groups = memory.pop("groups")
        memory["group_scores"] = {name: None if groups[0][name] is None
                                  else float(np.mean([group[name] for group in groups]))
                                  for name in FEATURE_GROUPS}

    return memories


def top_overlap(first, second, k=3):
    """The share of the k highest-scored links two explanations have in common. Only links with a
    score count (the ones the model can see), so a memory with fewer than k of them compares as
    many as it has. None when it has none."""
    k = min(k, int((first > 0).sum()), int((second > 0).sum()))
    if k == 0:
        return None
    top = [set(torch.topk(scores, k).indices.tolist()) for scores in (first, second)]
    return len(top[0] & top[1]) / k


def stability(records, k=3):
    """How much the explanations of one memory agree between explainer seeds: the mean top-k link
    overlap over every pair of seeds of every memory."""
    by_memory = {}
    for record in records:
        key = (record["seed"], record["severity"], record["row"])
        by_memory.setdefault(key, []).append(link_scores(record["edge_mask"]))

    overlaps = [top_overlap(scores[i], scores[j], k)
                for scores in by_memory.values()
                for i in range(len(scores)) for j in range(i + 1, len(scores))]
    overlaps = [overlap for overlap in overlaps if overlap is not None]
    return float(np.mean(overlaps)) if overlaps else float("nan")
