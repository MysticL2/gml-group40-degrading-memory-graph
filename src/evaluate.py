"""Metrics for test patients: one dict of plain numbers (ready for json.dump), pooled over patients.

    evaluate(data_list, node_preds, edge_scores, cues=None)
        data_list    patients (Data with y, edge_y, revealed, hops, cut_off, cue_first)
        node_preds   one long [n] per patient, 0 accessible / 1 hard / 2 lost
        edge_scores  one float [m] per patient, probability the link is BROKEN
        cues         optional, one {memory: (via, cue)} per patient: the link to follow from a telling of
                     the memory (via) to a neighbour (cue). Needs the eval-only alive_dist and unit fields.

The main number is macro-F1 on unrevealed memories: revealed ones are almost solved by counting answers.
Task 2 (links) uses broken = 1 - edge_y as the positive class.
"""
import numpy as np
import torch
from sklearn.metrics import average_precision_score, confusion_matrix, f1_score, roc_auc_score

NAMES = ["accessible", "hard", "lost"]


def np_(t):
    """A tensor or array as a numpy array."""
    return t.detach().cpu().numpy() if torch.is_tensor(t) else np.asarray(t)


def macro_f1(y, p):
    if len(y) == 0:
        return None
    return float(f1_score(y, p, labels=[0, 1, 2], average="macro", zero_division=0))


def per_class_f1(y, p):
    if len(y) == 0:
        return {name: None for name in NAMES}
    f = f1_score(y, p, labels=[0, 1, 2], average=None, zero_division=0)
    return {name: float(v) for name, v in zip(NAMES, f)}


def recall(hit, n):
    return {"recall": float(hit / n) if n else None, "n": int(n)}


def evaluate(data_list, node_preds, edge_scores, cues=None):
    """All metrics as a dict of floats, ints, lists and dicts (None where a metric is undefined)."""
    y = [np_(d.y).astype(int) for d in data_list]
    p = [np_(q).astype(int) for q in node_preds]
    shown = [np_(d.revealed).astype(bool) for d in data_list]
    Y, P, S = np.concatenate(y), np.concatenate(p), np.concatenate(shown)
    hops = np.concatenate([np_(d.hops).astype(int) for d in data_list])
    cut = np.concatenate([np_(d.cut_off).astype(bool) for d in data_list])
    U = ~S

    per_patient = [macro_f1(yi[~si], pi[~si]) for yi, pi, si in zip(y, p, shown)]
    per_patient = [f for f in per_patient if f is not None]

    out = {
        "n_patients": len(data_list),
        "n_memories": int(len(Y)),
        "macro_f1_unrevealed": macro_f1(Y[U], P[U]),
        "macro_f1_revealed": macro_f1(Y[S], P[S]),
        "macro_f1_all": macro_f1(Y, P),
        "macro_f1_unrevealed_patient_mean": float(np.mean(per_patient)) if per_patient else None,
        "macro_f1_unrevealed_patient_std": float(np.std(per_patient)) if per_patient else None,
        "per_class_f1_unrevealed": per_class_f1(Y[U], P[U]),
        "per_class_f1_all": per_class_f1(Y, P),
        "confusion_unrevealed": confusion_matrix(Y[U], P[U], labels=[0, 1, 2]).tolist(),
    }

    # hard to reach, by steps to the nearest accessible memory
    hard = U & (Y == 1)
    step = np.minimum(np.maximum(hops, 1), 3)
    out["hard_recall_by_hops_unrevealed"] = {
        key: recall(((P == 1) & hard & (step == k)).sum(), (hard & (step == k)).sum())
        for k, key in ((1, "1"), (2, "2"), (3, "3+"))}

    # weak but cut off: should be called lost
    out["cut_off_lost_recall"] = {
        "all": recall(((P == 2) & cut).sum(), cut.sum()),
        "unrevealed": recall(((P == 2) & cut & U).sum(), (cut & U).sum())}

    # task 2: links, positive = broken
    broken = np.concatenate([1 - np_(d.edge_y).astype(int) for d in data_list])
    score = np.concatenate([np_(s).astype(float) for s in edge_scores])
    two = len(np.unique(broken)) == 2
    out["edge_auroc_broken"] = float(roc_auc_score(broken, score)) if two else None
    out["edge_ap_broken"] = float(average_precision_score(broken, score)) if two else None

    if cues is not None:
        out.update(cue_metrics(data_list, cues))
    return out


def cue_valid(d, links, i, via, cue):
    """A cue (via, cue) for hard-to-reach memory i is valid if via is a telling of i, the link still
    works, and cue is exactly one step closer to an accessible memory (alive_dist == hops - 1)."""
    if hasattr(d, "unit") and d.unit is not None and int(d.unit[via]) != int(d.unit[i]):
        return False
    works = links.get((min(via, cue), max(via, cue)))
    return works == 1 and int(d.alive_dist[cue]) == int(d.hops[i]) - 1


def cue_metrics(data_list, cues):
    """Cue scores over true hard-to-reach memories, for all of them and for the unrevealed ones only.
    cues: one {memory: (via, cue)} per patient. A missing cue counts as invalid."""
    count = {k: {"n": 0, "covered": 0, "valid": 0, "hit": 0, "hit_n": 0} for k in ("", "_unrevealed")}
    for d, cue in zip(data_list, cues):
        y, shown = np_(d.y).astype(int), np_(d.revealed).astype(bool)
        first = np_(d.cue_first).astype(int)
        ei, ok = np_(d.und_edge_index).astype(int), np_(d.edge_y).astype(int)
        links = {(min(a, b), max(a, b)): int(w) for a, b, w in zip(ei[0], ei[1], ok)}
        cue = {int(k): (int(v[0]), int(v[1])) for k, v in cue.items() if v is not None}
        for i in np.flatnonzero(y == 1).tolist():
            for key in ("",) + (("_unrevealed",) if not shown[i] else ()):
                c = count[key]
                c["n"] += 1
                c["hit_n"] += first[i] >= 0
                if i in cue:
                    via, to = cue[i]
                    c["covered"] += 1
                    c["valid"] += cue_valid(d, links, i, via, to)
                    c["hit"] += first[i] >= 0 and to == first[i]
    out = {}
    for key, c in count.items():
        out["cue_valid_rate" + key] = c["valid"] / c["n"] if c["n"] else None
        out["cue_valid_given_coverage" + key] = c["valid"] / c["covered"] if c["covered"] else None
        out["cue_coverage" + key] = c["covered"] / c["n"] if c["n"] else None
        out["cue_hit1" + key] = c["hit"] / c["hit_n"] if c["hit_n"] else None
        out["cue_n" + key] = int(c["n"])
    return {k: float(v) if isinstance(v, (float, np.floating)) else v for k, v in out.items()}
