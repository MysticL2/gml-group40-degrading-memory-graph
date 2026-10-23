"""Three reference rules with no learning beyond counting. They set the bar for the graph transformer.

Each rule only uses what a carer could know: the healthy graph (session, turns, retold group) and the
patient's answer log (data.obs = [revealed, revealed * answers/5]). fit() may count training labels;
predict_*() never reads y, edge_y or the eval-only fields.

    MostCommon   every memory gets the most common training label
    SessionRule  the newest third (picked exactly like simulate() picks seeds) is damaged
    BayesRecall  session group prior x the answer count of a revealed memory
    NeighbourRule  damaged -> lost, one link from a damaged memory -> hard, the rest accessible
    CueRule      for a memory, a link (via, cue) to a neighbour that is most likely still accessible

    rule = SessionRule(g).fit(train)
    rule.predict_nodes(data)   long [n], 0 accessible / 1 hard / 2 lost
    rule.predict_edges(data)   float [m], probability the link is BROKEN
"""
import os
import sys

import numpy as np
import torch
from scipy.stats import binom

sys.path.insert(0, os.path.dirname(__file__))
from simulate import DEFAULTS, age_key, units


def np_(t):
    """A tensor or array as a numpy array."""
    return t.detach().cpu().numpy() if torch.is_tensor(t) else np.asarray(t)


def damaged_mask(g, seed_frac=DEFAULTS["seed_frac"]):
    """True for the memories simulate() would pick as seeds with seeds_by="age": whole units, newest
    first by their first telling, until round(seed_frac * n) memories are covered."""
    n = g.number_of_nodes()
    groups = units(g)
    order = sorted(groups, key=lambda u: min(age_key(g, i) for i in groups[u]), reverse=True)
    mask, covered = np.zeros(n, dtype=bool), 0
    for u in order:
        if covered >= round(seed_frac * n):
            break
        mask[groups[u]] = True
        covered += len(groups[u])
    return mask


def answers_of(data):
    """(revealed bool [n], answers int [n]) read from data.obs only."""
    obs = np_(data.obs)
    return obs[:, 0] > 0.5, np.rint(obs[:, 1] * 5).astype(int)


def edge_ends(data):
    ei = np_(data.und_edge_index)
    return ei[0], ei[1]


class MostCommon:
    """Every memory gets the most common training label; every link the training broken share."""

    def __init__(self, g):
        self.g = g

    def fit(self, train):
        y = np.concatenate([np_(d.y) for d in train])
        self.label = int(np.bincount(y, minlength=3).argmax())
        self.broken = float(np.mean(np.concatenate([1 - np_(d.edge_y) for d in train])))
        return self

    def predict_nodes(self, data):
        return torch.full((np_(data.obs).shape[0],), self.label, dtype=torch.long)

    def predict_edges(self, data):
        return torch.full((np_(data.und_edge_index).shape[1],), self.broken, dtype=torch.float)


class SessionRule:
    """Newest third = damaged. Damaged memories get hard or lost, whichever is more common among the
    damaged training memories; the rest are accessible. A link is broken if either end is damaged."""

    def __init__(self, g, seed_frac=DEFAULTS["seed_frac"]):
        self.g = g
        self.damaged = damaged_mask(g, seed_frac)

    def fit(self, train):
        counts = np.zeros(3)
        for d in train:
            counts += np.bincount(np_(d.y)[self.damaged], minlength=3)
        self.damaged_label = 1 if counts[1] > counts[2] else 2
        return self

    def predict_nodes(self, data):
        return torch.tensor(np.where(self.damaged, self.damaged_label, 0), dtype=torch.long)

    def predict_edges(self, data):
        a, b = edge_ends(data)
        return torch.tensor((self.damaged[a] | self.damaged[b]).astype(np.float32))


class BayesRecall:
    """Answers + session group, no links. Prior pi_g(y) per group (damaged by the session rule or not);
    a revealed memory with a correct answers out of 5 gets argmax pi_g(y) * Binom(a; 5, p_y), an
    unrevealed one argmax pi_g(y). A link is broken unless both ends are accessible."""

    def __init__(self, g, seed_frac=DEFAULTS["seed_frac"], tries=DEFAULTS["tries"]):
        self.g = g
        self.damaged = damaged_mask(g, seed_frac)
        self.tries = tries

    def fit(self, train):
        counts = np.zeros((2, 3))
        rate_sum, rate_n = np.zeros(3), np.zeros(3)
        for d in train:
            y = np_(d.y)
            for grp in (0, 1):
                counts[grp] += np.bincount(y[self.damaged == grp], minlength=3)
            shown, a = answers_of(d)
            for c in range(3):
                pick = shown & (y == c)
                rate_sum[c] += (a[pick] / self.tries).sum()
                rate_n[c] += pick.sum()
        self.prior = counts / np.maximum(counts.sum(1, keepdims=True), 1)
        rate = np.where(rate_n > 0, rate_sum / np.maximum(rate_n, 1), 0.5)
        self.rate = np.clip(rate, 0.01, 0.99)
        return self

    def posterior(self, data):
        """P(y | group, answers) per memory, [n, 3]; the prior alone for unrevealed memories."""
        shown, a = answers_of(data)
        prior = self.prior[self.damaged.astype(int)]
        like = binom.pmf(a[:, None], self.tries, self.rate[None, :])
        post = np.where(shown[:, None], prior * like, prior)
        total = post.sum(1, keepdims=True)
        return np.where(total > 0, post / np.where(total > 0, total, 1), 1 / 3)

    def predict_nodes(self, data):
        return torch.tensor(self.posterior(data).argmax(1), dtype=torch.long)

    def predict_edges(self, data):
        ok = self.posterior(data)[:, 0]
        a, b = edge_ends(data)
        return torch.tensor(1 - ok[a] * ok[b], dtype=torch.float)


def exposed_mask(g, damaged):
    """True for the memories not damaged whose unit has a healthy link to a damaged memory (the units
    simulate() may spread to)."""
    out = np.zeros(len(damaged), dtype=bool)
    for members in units(g).values():
        if not damaged[members[0]] and any(damaged[j] for i in members for j in g[i]):
            out[members] = True
    return out


class NeighbourRule:
    """One-hop rule: damaged -> lost, exposed (one link from a damaged memory) -> hard, the rest
    accessible. A link is broken (1.0) if either end is damaged, a coin flip (0.5) if either end is
    exposed, else it works (0.0)."""

    def __init__(self, g, seed_frac=DEFAULTS["seed_frac"]):
        self.g = g
        self.damaged = damaged_mask(g, seed_frac)
        self.exposed = exposed_mask(g, self.damaged)

    def fit(self, train):
        return self

    def predict_nodes(self, data):
        return torch.tensor(np.where(self.damaged, 2, np.where(self.exposed, 1, 0)), dtype=torch.long)

    def predict_edges(self, data):
        a, b = edge_ends(data)
        dmg = self.damaged[a] | self.damaged[b]
        exp = self.exposed[a] | self.exposed[b]
        return torch.tensor(np.where(dmg, 1.0, np.where(exp, 0.5, 0.0)), dtype=torch.float)


class CueRule:
    """A cue for a memory: a healthy link (via, cue), via a telling of the memory (its own unit) and cue
    outside it. Prefer a cue neither damaged nor exposed, then one not damaged, then any; ties go to
    the lowest (cue, via)."""

    def __init__(self, g, seed_frac=DEFAULTS["seed_frac"]):
        self.g = g
        self.damaged = damaged_mask(g, seed_frac)
        self.exposed = exposed_mask(g, self.damaged)
        self.unit_of = {i: tuple(members) for members in units(g).values() for i in members}

    def fit(self, train):
        return self

    def tier(self, cue):
        return 2 if self.damaged[cue] else 1 if self.exposed[cue] else 0

    def predict_cues(self, data, memories=None):
        """{memory: (via, cue)} for the given memories (default: the ones NeighbourRule calls hard).
        Memories with no candidate link are left out."""
        if memories is None:
            memories = np.flatnonzero(self.exposed).tolist()
        out = {}
        for m in memories:
            unit = self.unit_of[int(m)]
            cands = [(self.tier(c), c, v) for v in unit for c in self.g[v] if c not in unit]
            if cands:
                _, c, v = min(cands)
                out[int(m)] = (int(v), int(c))
        return out
