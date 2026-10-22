"""Evaluation metrics for memory-state node classification."""

import numpy as np
import torch
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support


CLASS_NAMES = ("accessible", "hard", "lost")
CLASS_IDS = tuple(range(len(CLASS_NAMES)))
PRIMARY_SUBSET = "unrevealed"
PRIMARY_METRIC = "macro_f1"


def _as_1d_cpu_tensor(values, name):
    """Detach a tensor-like value and validate that it is one-dimensional."""
    tensor = torch.as_tensor(values).detach().cpu()
    if tensor.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional, got shape {tuple(tensor.shape)}")
    return tensor


def classification_metrics(y_true, y_pred):
    """Return JSON-serializable metrics for one collection of nodes.

    Macro-F1 always averages the three project classes. Balanced accuracy is
    the mean recall of classes represented in ``y_true`` so an empty class in
    a small individual run does not introduce an artificial zero.
    """
    y_true = _as_1d_cpu_tensor(y_true, "y_true").to(torch.long)
    y_pred = _as_1d_cpu_tensor(y_pred, "y_pred").to(torch.long)
    if y_true.shape != y_pred.shape:
        raise ValueError(
            f"y_true and y_pred must have the same shape, got "
            f"{tuple(y_true.shape)} and {tuple(y_pred.shape)}"
        )

    n = y_true.numel()
    if n == 0:
        return {
            "n": 0,
            "accuracy": None,
            "balanced_accuracy": None,
            "macro_f1": None,
            "per_class": {},
            "confusion_matrix": [[0] * len(CLASS_NAMES) for _ in CLASS_NAMES],
        }

    valid = set(CLASS_IDS)
    invalid_true = set(y_true.tolist()) - valid
    invalid_pred = set(y_pred.tolist()) - valid
    if invalid_true or invalid_pred:
        raise ValueError(
            f"labels must be in {sorted(valid)}; invalid targets={sorted(invalid_true)}, "
            f"invalid predictions={sorted(invalid_pred)}"
        )

    truth = y_true.numpy()
    prediction = y_pred.numpy()
    precision, recall, f1, support = precision_recall_fscore_support(
        truth,
        prediction,
        labels=CLASS_IDS,
        zero_division=0,
    )
    represented = support > 0

    per_class = {}
    for index, name in enumerate(CLASS_NAMES):
        per_class[name] = {
            "precision": float(precision[index]),
            "recall": float(recall[index]),
            "f1": float(f1[index]),
            "support": int(support[index]),
        }

    return {
        "n": int(n),
        "accuracy": float(np.mean(truth == prediction)),
        "balanced_accuracy": float(np.mean(recall[represented])),
        "macro_f1": float(np.mean(f1)),
        "per_class": per_class,
        "confusion_matrix": confusion_matrix(
            truth, prediction, labels=CLASS_IDS
        ).astype(int).tolist(),
    }


def evaluate_predictions(y_true, y_pred, revealed):
    """Report metrics over all, revealed, and unrevealed memories."""
    y_true = _as_1d_cpu_tensor(y_true, "y_true").to(torch.long)
    y_pred = _as_1d_cpu_tensor(y_pred, "y_pred").to(torch.long)
    revealed = _as_1d_cpu_tensor(revealed, "revealed").to(torch.bool)
    if not (y_true.shape == y_pred.shape == revealed.shape):
        raise ValueError("y_true, y_pred, and revealed must have the same shape")

    return {
        "all": classification_metrics(y_true, y_pred),
        "revealed": classification_metrics(y_true[revealed], y_pred[revealed]),
        "unrevealed": classification_metrics(y_true[~revealed], y_pred[~revealed]),
    }


def evaluate_logits(logits, y_true, revealed):
    """Convert model logits to predictions and evaluate all three subsets."""
    logits = torch.as_tensor(logits).detach().cpu()
    if logits.ndim != 2 or logits.shape[1] != len(CLASS_NAMES):
        raise ValueError(
            f"logits must have shape [num_nodes, {len(CLASS_NAMES)}], "
            f"got {tuple(logits.shape)}"
        )
    return evaluate_predictions(y_true, logits.argmax(dim=1), revealed)


def primary_score(report):
    """Return the validation score used for checkpointing and early stopping."""
    score = report[PRIMARY_SUBSET][PRIMARY_METRIC]
    if score is None:
        raise ValueError("cannot compute the primary score without unrevealed memories")
    return score
