"""Tests for the reference rules and the metrics, on small hand-made graphs and patients.
Run from the main folder: python -m unittest tests.test_baselines"""
import json
import os
import sys
import unittest

import networkx as nx
import numpy as np
import torch
from torch_geometric.data import Data

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from baselines import BayesRecall, CueRule, MostCommon, NeighbourRule, SessionRule, damaged_mask
from evaluate import evaluate
from simulate import cue_path, simulate, surviving_graph, units


def memories(n=18, per_session=3):
    """Memories in sessions of 3 (lines 0, 1, 2), a ring with some chords, and two retold groups:
    memory 1 (session 1) is retold as 16 (session 6), memory 10 (session 4) as 13 (session 5)."""
    g = nx.cycle_graph(n)
    g.add_edges_from((i, (i + 5) % n) for i in range(0, n, 2))
    for i in g:
        s = i // per_session + 1
        g.nodes[i].update(session=s, turns=[(s, 10 + i % per_session)], group=None)
    g.nodes[1]["group"] = g.nodes[16]["group"] = 0
    g.nodes[10]["group"] = g.nodes[13]["group"] = 1
    return g


def patient(g, run):
    """A patient Data with the contract fields, built by hand from one simulate() run."""
    n = g.number_of_nodes()
    alive = surviving_graph(g, run["state"], run["edge_y"])
    strong = [i for i in g if run["state"][i] == "strong"]
    dist = nx.multi_source_dijkstra_path_length(alive, strong) if strong else {}
    unit_id = {i: k for k, members in enumerate(units(g).values()) for i in members}
    pairs = list(run["edge_y"])
    shown = torch.tensor([run["revealed"][i] for i in range(n)])
    a = torch.tensor([run["answers"][i] for i in range(n)], dtype=torch.float)
    first = [cue_path(g, run, i)[1] if run["y"][i] == 1 else -1 for i in range(n)]
    return Data(
        obs=torch.stack([shown.float(), shown.float() * a / 5], 1),
        y=torch.tensor([run["y"][i] for i in range(n)]),
        edge_y=torch.tensor([run["edge_y"][e] for e in pairs], dtype=torch.float),
        und_edge_index=torch.tensor(pairs).t().contiguous(),
        revealed=shown,
        hops=torch.tensor([run["hops"].get(i, -1) for i in range(n)]),
        cut_off=torch.tensor([run["cause"][i] == "cut_off" for i in range(n)]),
        cue_first=torch.tensor(first),
        alive_dist=torch.tensor([int(dist[i]) if i in dist else -1 for i in range(n)]),
        unit=torch.tensor([unit_id[i] for i in range(n)]),
        num_nodes=n)


def true_cues(g, run):
    """{hard memory: (via, cue)}: the first link of cue_path that leaves the memory's unit."""
    unit_id = {i: k for k, members in enumerate(units(g).values()) for i in members}
    out = {}
    for i in g:
        path = cue_path(g, run, i)
        if path:
            k = next(k for k, j in enumerate(path) if unit_id[j] != unit_id[i])
            out[i] = (path[k - 1], path[k])
    return out


def patients(g, seeds, **settings):
    return [patient(g, simulate(g, s, **settings)) for s in seeds]


class SessionRuleTest(unittest.TestCase):
    def test_marks_exactly_the_simulator_seeds(self):
        """With p_erase=1 no seed is relabelled cut_off, so cause == "seed" is exactly the seed set."""
        g = memories()
        marked = set(np.flatnonzero(damaged_mask(g)).tolist())
        for s in range(5):
            r = simulate(g, s, p_erase=1)
            self.assertEqual(marked, {i for i, c in r["cause"].items() if c == "seed"})
        self.assertNotIn(16, marked)  # retold from session 1: old
        self.assertTrue({10, 13} <= marked)  # a group is marked whole

    def test_damaged_get_the_more_common_bad_label(self):
        g = memories()
        rule = SessionRule(g).fit(patients(g, range(10), p_erase=1))
        self.assertEqual(rule.damaged_label, 2)
        rule = SessionRule(g).fit(patients(g, range(10), p_erase=0, p_break=0))
        self.assertEqual(rule.damaged_label, 1)
        pred = rule.predict_nodes(patient(g, simulate(g, 99))).numpy()
        self.assertTrue(np.all(pred[rule.damaged] == 1) and np.all(pred[~rule.damaged] == 0))

    def test_edges_broken_if_either_end_damaged(self):
        g = memories()
        d = patient(g, simulate(g, 0))
        rule = SessionRule(g).fit([d])
        score = rule.predict_edges(d).numpy()
        for k, (a, b) in enumerate(d.und_edge_index.t().tolist()):
            self.assertEqual(score[k], float(rule.damaged[a] or rule.damaged[b]))


class BayesRecallTest(unittest.TestCase):
    def setUp(self):
        self.g = memories()
        self.train = patients(self.g, range(40), reveal_frac=0.5)
        self.rule = BayesRecall(self.g).fit(self.train)

    def test_fitted_rates_are_sensible(self):
        p = self.rule.rate
        self.assertTrue(p[0] > 0.7 and p[1] < 0.6 and p[2] < 0.2, p)

    def test_answers_decide_a_revealed_memory(self):
        d = patient(self.g, simulate(self.g, 100))
        i = int(np.flatnonzero(~self.rule.damaged)[0])  # an old memory: accessible is possible
        d.obs[i] = torch.tensor([1.0, 1.0])
        self.assertEqual(int(self.rule.predict_nodes(d)[i]), 0)
        d.obs[i] = torch.tensor([1.0, 0.0])
        self.assertNotEqual(int(self.rule.predict_nodes(d)[i]), 0)

    def test_unrevealed_get_the_prior_argmax(self):
        d = patient(self.g, simulate(self.g, 100))
        d.obs[:] = 0
        pred = self.rule.predict_nodes(d).numpy()
        want = self.rule.prior.argmax(1)[self.rule.damaged.astype(int)]
        self.assertTrue(np.array_equal(pred, want))
        self.assertEqual(self.rule.prior.argmax(1)[0], 0)  # old memories: mostly accessible

    def test_edge_scores_are_probabilities(self):
        d = patient(self.g, simulate(self.g, 100))
        s = self.rule.predict_edges(d)
        self.assertEqual(s.shape, (d.und_edge_index.shape[1],))
        self.assertTrue(bool(((s >= 0) & (s <= 1)).all()))


class MostCommonTest(unittest.TestCase):
    def test_constant_label_and_broken_share(self):
        g = memories()
        train = patients(g, range(10))
        rule = MostCommon(g).fit(train)
        y = torch.cat([d.y for d in train])
        self.assertEqual(rule.label, int(torch.bincount(y).argmax()))
        d = patient(g, simulate(g, 50))
        self.assertTrue(bool((rule.predict_nodes(d) == rule.label).all()))
        broken = float(torch.cat([1 - d.edge_y for d in train]).mean())
        self.assertTrue(torch.allclose(rule.predict_edges(d), torch.full((d.und_edge_index.shape[1],), broken)))


class NoPeeking(unittest.TestCase):
    def test_predictions_ignore_labels(self):
        g = memories()
        train = patients(g, range(10))
        d = patient(g, simulate(g, 77))
        for cls in (MostCommon, SessionRule, BayesRecall, NeighbourRule):
            rule = cls(g).fit(train)
            nodes, edges = rule.predict_nodes(d).clone(), rule.predict_edges(d).clone()
            bad = d.clone()
            bad.y = torch.randint(0, 3, bad.y.shape)
            bad.edge_y = 1 - bad.edge_y
            bad.revealed = ~bad.revealed
            bad.hops = torch.full_like(bad.hops, 7)
            bad.cut_off = ~bad.cut_off
            bad.cue_first = torch.full_like(bad.cue_first, 3)
            bad.alive_dist = torch.full_like(bad.alive_dist, 5)
            self.assertTrue(torch.equal(nodes, rule.predict_nodes(bad)), cls.__name__)
            self.assertTrue(torch.equal(edges, rule.predict_edges(bad)), cls.__name__)
        cue = CueRule(g).fit(train)
        self.assertEqual(cue.predict_cues(d), cue.predict_cues(bad))


def small_patient():
    """6 memories, 3 links. Unrevealed: 0..4; memory 5 is revealed."""
    return Data(
        obs=torch.zeros(6, 2),
        y=torch.tensor([0, 1, 1, 1, 2, 2]),
        edge_y=torch.tensor([1.0, 0.0, 0.0]),
        und_edge_index=torch.tensor([[0, 1, 2], [1, 2, 3]]),
        revealed=torch.tensor([False, False, False, False, False, True]),
        hops=torch.tensor([-1, 1, 2, 4, -1, -1]),
        cut_off=torch.tensor([False, False, False, False, True, False]),
        cue_first=torch.tensor([-1, 0, 1, 2, -1, -1]),
        num_nodes=6)


class EvaluateTest(unittest.TestCase):
    def test_perfect_prediction(self):
        g = memories()
        runs = [simulate(g, s) for s in range(5)]
        data = [patient(g, r) for r in runs]
        cues = [true_cues(g, r) for r in runs]
        out = evaluate(data, [d.y for d in data], [1 - d.edge_y for d in data], cues)
        self.assertEqual(out["macro_f1_unrevealed"], 1.0)
        self.assertEqual(out["macro_f1_all"], 1.0)
        self.assertEqual(out["edge_auroc_broken"], 1.0)
        self.assertEqual(out["edge_ap_broken"], 1.0)
        self.assertEqual(out["cue_valid_rate"], 1.0)
        self.assertEqual(out["cue_valid_rate_unrevealed"], 1.0)
        self.assertEqual(out["cue_coverage"], 1.0)
        self.assertGreater(out["cue_n"], 0)
        self.assertEqual(out["n_patients"], 5)
        self.assertEqual(out["n_memories"], 5 * 18)

    def test_hand_computed_case(self):
        d = small_patient()
        pred = np.array([0, 1, 0, 1, 2, 1])  # numpy input on purpose
        out = evaluate([d], [pred], [np.array([0.5, 0.9, 0.2])])
        self.assertEqual(out["confusion_unrevealed"], [[1, 0, 0], [1, 2, 0], [0, 0, 1]])
        h = out["hard_recall_by_hops_unrevealed"]
        self.assertEqual(h["1"], {"recall": 1.0, "n": 1})
        self.assertEqual(h["2"], {"recall": 0.0, "n": 1})
        self.assertEqual(h["3+"], {"recall": 1.0, "n": 1})
        self.assertEqual(out["cut_off_lost_recall"]["all"], {"recall": 1.0, "n": 1})
        self.assertEqual(out["edge_auroc_broken"], 0.5)  # broken = [0, 1, 1]: 0.9 > 0.5 but 0.2 < 0.5
        # unrevealed: accessible f1 2/3, hard 0.8, lost 1
        self.assertAlmostEqual(out["macro_f1_unrevealed"], (2 / 3 + 0.8 + 1) / 3)
        json.dumps(out)

    def test_json_and_one_class_edges(self):
        d = small_patient()
        d.edge_y = torch.ones(3)
        out = evaluate([d, d], [d.y, d.y], [torch.rand(3), torch.rand(3)])
        self.assertIsNone(out["edge_auroc_broken"])
        self.assertNotIn("cue_hit1", out)
        json.loads(json.dumps(out))


def chain_with_retelling():
    """Memories 0 - 1 - ... - 8 in a line, memory i from session i + 1; memory 5 retells memory 2
    (so the unit {2, 5} is as old as session 3); memory 9 is from session 0 and has no links.
    Damaged: the newest 3 = {6, 7, 8}; exposed: the unit {2, 5} (5 is linked to 6)."""
    g = nx.path_graph(9)
    g.add_node(9)
    for i in g:
        g.nodes[i].update(session=i + 1 if i < 9 else 0, turns=[], group=None)
    g.nodes[2]["group"] = g.nodes[5]["group"] = 0
    return g


def edges_of(g):
    pairs = sorted(tuple(sorted(e)) for e in g.edges())
    return Data(obs=torch.zeros(g.number_of_nodes(), 2), und_edge_index=torch.tensor(pairs).t(),
                num_nodes=g.number_of_nodes()), pairs


class NeighbourRuleTest(unittest.TestCase):
    def test_labels(self):
        g = chain_with_retelling()
        d, _ = edges_of(g)
        rule = NeighbourRule(g).fit([])
        self.assertEqual(rule.predict_nodes(d).tolist(), [0, 0, 1, 0, 0, 1, 2, 2, 2, 0])

    def test_edges(self):
        g = chain_with_retelling()
        d, pairs = edges_of(g)
        score = dict(zip(pairs, NeighbourRule(g).predict_edges(d).tolist()))
        self.assertEqual(score, {(0, 1): 0.0, (1, 2): 0.5, (2, 3): 0.5, (3, 4): 0.0, (4, 5): 0.5,
                                 (5, 6): 1.0, (6, 7): 1.0, (7, 8): 1.0})


class CueRuleTest(unittest.TestCase):
    def test_preference_order(self):
        g = chain_with_retelling()
        d, _ = edges_of(g)
        cues = CueRule(g).predict_cues(d, [5, 6, 7, 9])
        self.assertEqual(cues[5], (2, 1))  # healthy cues 1, 3 (via 2) and 4 (via 5): lowest is 1
        self.assertEqual(cues[6], (6, 5))  # 5 is exposed, 7 is damaged
        self.assertEqual(cues[7], (7, 6))  # both damaged: lowest cue
        self.assertNotIn(9, cues)  # no links

    def test_default_memories_are_the_exposed_ones(self):
        g = chain_with_retelling()
        d, _ = edges_of(g)
        self.assertEqual(set(CueRule(g).predict_cues(d)), {2, 5})


def cue_patient():
    """7 memories. Accessible 0 and 6; hard 1, 3 (1 step), 2 (2 steps), and the unit {4, 5}
    (1 step: 4 - 6). Link (0, 2) is broken. Memory 1 is revealed."""
    pairs = [(0, 1), (0, 2), (1, 2), (2, 3), (3, 6), (4, 6)]
    return Data(
        obs=torch.zeros(7, 2),
        y=torch.tensor([0, 1, 1, 1, 1, 1, 0]),
        edge_y=torch.tensor([1.0, 0.0, 1.0, 1.0, 1.0, 1.0]),
        und_edge_index=torch.tensor(pairs).t(),
        revealed=torch.tensor([False, True, False, False, False, False, False]),
        hops=torch.tensor([-1, 1, 2, 1, 1, 1, -1]),
        cut_off=torch.zeros(7, dtype=torch.bool),
        cue_first=torch.tensor([-1, 0, 1, 6, 6, 4, -1]),  # 5's first step is its retelling 4
        alive_dist=torch.tensor([0, 1, 2, 1, 1, 1, 0]),
        unit=torch.tensor([0, 1, 2, 3, 4, 4, 5]),
        num_nodes=7)


class CueMetricTest(unittest.TestCase):
    def test_hand_computed_valid_cues(self):
        d = cue_patient()
        cues = {1: (1, 0),   # valid, one step
                2: (2, 0),   # link broken: invalid
                3: (3, 2),   # 2 is 2 steps away, not 0: invalid
                5: (4, 6)}   # valid, via the retelling 4; memory 4 has no cue: invalid
        out = evaluate([d], [d.y], [1 - d.edge_y], [cues])
        self.assertEqual(out["cue_n"], 5)
        self.assertEqual(out["cue_valid_rate"], 2 / 5)
        self.assertEqual(out["cue_coverage"], 4 / 5)
        self.assertEqual(out["cue_valid_given_coverage"], 2 / 4)
        self.assertEqual(out["cue_hit1"], 1 / 5)
        self.assertEqual(out["cue_n_unrevealed"], 4)
        self.assertEqual(out["cue_valid_rate_unrevealed"], 1 / 4)
        self.assertEqual(out["cue_coverage_unrevealed"], 3 / 4)
        self.assertEqual(out["cue_valid_given_coverage_unrevealed"], 1 / 3)
        self.assertEqual(out["cue_hit1_unrevealed"], 0.0)
        json.dumps(out)

    def test_via_must_be_a_telling(self):
        d = cue_patient()
        out = evaluate([d], [d.y], [1 - d.edge_y], [{3: (4, 6)}])  # a working link, but not from memory 3
        self.assertEqual(out["cue_valid_rate"], 0.0)

    def test_cue_rule_on_simulated_patients(self):
        g = memories()
        data = patients(g, range(5))
        rule = CueRule(g)
        cues = [rule.predict_cues(d, np.flatnonzero(d.y.numpy() == 1).tolist()) for d in data]
        out = evaluate(data, [d.y for d in data], [1 - d.edge_y for d in data], cues)
        self.assertGreater(out["cue_valid_rate"], 0.0)
        json.dumps(out)


if __name__ == "__main__":
    unittest.main()
