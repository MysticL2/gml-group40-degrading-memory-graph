"""Tests for the graph-transformer tensors, on Calvin's real graph. Run from the main folder:
    python -m unittest tests.test_features
The first run builds the graph (about a minute) and caches it in outputs/graphs/."""
import os
import sys
import unittest

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from config import GT_RWSE_STEPS
from features import (EDGE_DIM, NODE_DIM, OBS_DIM, PE_DIM, base_data, first_cue_steps, load_calvin,
                      make_patients, patient_data)
from simulate import cue_path, simulate, units

SEEDS = [0, 1, 2, 7, 42]
FIXED = ["x", "pe", "edge_index", "edge_attr", "und_edge_index", "und_edge_attr"]
ISOLATED_COL = NODE_DIM - 1


class Features(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.g = load_calvin()
        cls.base = base_data(cls.g)
        cls.runs = [simulate(cls.g, s) for s in SEEDS]
        cls.patients = [patient_data(cls.base, cls.g, r) for r in cls.runs]

    def test_shapes_and_dtypes(self):
        n, m = self.g.number_of_nodes(), self.g.number_of_edges()
        self.assertEqual((n, m), (136, 540))
        self.assertEqual(NODE_DIM, 43)
        self.assertEqual(PE_DIM, GT_RWSE_STEPS)
        p = self.patients[0]
        want = {
            "x": ((n, NODE_DIM), torch.float), "pe": ((n, PE_DIM), torch.float),
            "edge_index": ((2, 2 * m), torch.long), "edge_attr": ((2 * m, EDGE_DIM), torch.float),
            "und_edge_index": ((2, m), torch.long), "und_edge_attr": ((m, EDGE_DIM), torch.float),
            "obs": ((n, OBS_DIM), torch.float), "y": ((n,), torch.long), "edge_y": ((m,), torch.float),
            "revealed": ((n,), torch.bool), "hops": ((n,), torch.long), "cut_off": ((n,), torch.bool),
            "cue_first": ((n,), torch.long), "alive_dist": ((n,), torch.long), "unit": ((n,), torch.long),
        }
        for key, (shape, dtype) in want.items():
            self.assertEqual(tuple(p[key].shape), shape, key)
            self.assertEqual(p[key].dtype, dtype, key)
        self.assertEqual(p.num_nodes, n)
        self.assertEqual(p.edge_index.shape[1], 1080)
        self.assertIsInstance(p.sim_seed, int)

    def test_finite(self):
        for p in self.patients:
            for key in FIXED + ["obs", "edge_y"]:
                self.assertTrue(torch.isfinite(p[key]).all(), key)

    def test_edge_order_matches_simulator(self):
        und = [tuple(e) for e in self.base.und_edge_index.t().tolist()]
        self.assertEqual(und, list(self.runs[0]["edge_y"]))
        self.assertTrue(all(a < b for a, b in und))

    def test_both_directions(self):
        directed = {tuple(e) for e in self.base.edge_index.t().tolist()}
        self.assertEqual(len(directed), 1080)
        for a, b in self.g.edges():
            self.assertIn((a, b), directed)
            self.assertIn((b, a), directed)
        # the same 8 numbers in both directions and in und_edge_attr
        attr = {tuple(e): self.base.edge_attr[k] for k, e in enumerate(self.base.edge_index.t().tolist())}
        for k, (a, b) in enumerate(self.base.und_edge_index.t().tolist()):
            self.assertTrue(torch.equal(attr[(a, b)], self.base.und_edge_attr[k]))
            self.assertTrue(torch.equal(attr[(b, a)], self.base.und_edge_attr[k]))

    def test_edge_features(self):
        e = self.base.und_edge_attr
        self.assertTrue((e[:, :3].sum(1) >= 1).all())  # every link has a type
        is_term = e[:, 1] == 1
        self.assertTrue((e[is_term, 5:].sum(1) == 1).all())
        self.assertTrue((e[~is_term, 3:4].abs().sum() == 0) and (e[~is_term, 5:].sum() == 0))
        self.assertAlmostEqual(e[:, 3].max().item(), 1.0, places=6)
        self.assertTrue(((e[:, 2] == 1) == (e[:, 4] > 0)).all())

    def test_fixed_parts_are_the_same_for_every_patient(self):
        for p in self.patients[1:]:
            for key in FIXED:
                self.assertTrue(torch.equal(p[key], self.patients[0][key]), key)
        self.assertTrue(any(not torch.equal(p.y, self.patients[0].y) for p in self.patients[1:]))
        self.assertTrue(any(not torch.equal(p.obs, self.patients[0].obs) for p in self.patients[1:]))

    def test_base_is_not_changed(self):
        self.assertFalse(hasattr(self.base, "obs") and self.base.obs is not None)
        self.assertNotIn("y", self.base.keys())

    def test_obs_hides_unrevealed_answers(self):
        for p, r in zip(self.patients, self.runs):
            for i in range(p.num_nodes):
                if r["revealed"][i]:
                    self.assertEqual(p.obs[i, 0].item(), 1.0)
                    self.assertAlmostEqual(p.obs[i, 1].item() * 5, r["answers"][i], places=5)
                else:
                    self.assertEqual(p.obs[i].tolist(), [0.0, 0.0])
            self.assertEqual(p.revealed.tolist(), [r["revealed"][i] for i in range(p.num_nodes)])
            # some unrevealed memories do have answers in the run, and they must not show
            self.assertTrue(any(r["answers"][i] > 0 for i in r["answers"] if not r["revealed"][i]))

    def test_targets_match_the_run(self):
        for p, r in zip(self.patients, self.runs):
            n = p.num_nodes
            self.assertEqual(p.y.tolist(), [r["y"][i] for i in range(n)])
            self.assertEqual(p.edge_y.tolist(), [float(v) for v in r["edge_y"].values()])
            self.assertEqual(p.cut_off.tolist(), [r["cause"][i] == "cut_off" for i in range(n)])
            self.assertEqual(p.sim_seed, r["seed"])
            for i in range(n):
                if r["y"][i] == 1:
                    self.assertEqual(p.hops[i].item(), r["hops"][i])
                    self.assertEqual(p.cue_first[i].item(), cue_path(self.g, r, i)[1])
                else:
                    self.assertEqual(p.hops[i].item(), -1)
                    self.assertEqual(p.cue_first[i].item(), -1)

    def test_alive_dist(self):
        for p, r in zip(self.patients, self.runs):
            for i in range(p.num_nodes):
                d = p.alive_dist[i].item()
                if r["y"][i] == 0:
                    self.assertEqual(d, 0)
                elif r["y"][i] == 1:
                    self.assertEqual(d, r["hops"][i])
                else:
                    self.assertTrue(r["state"][i] == "erased" or r["cause"][i] == "cut_off")
                    self.assertEqual(d, -1)
            self.assertTrue((p.alive_dist[p.y != 0] != 0).all())  # 0 exactly where accessible

    def test_unit(self):
        groups = list(units(self.g).values())
        u = self.patients[0].unit
        self.assertEqual(len(set(u.tolist())), len(groups))
        for k, members in enumerate(groups):
            self.assertEqual(set(u[members].tolist()), {k})
        for i in self.g:
            gid = self.g.nodes[i]["group"]
            if gid is not None:
                same = [j for j in self.g if self.g.nodes[j]["group"] == gid]
                self.assertTrue((u[same] == u[i]).all())
        for p in self.patients[1:]:
            self.assertTrue(torch.equal(p.unit, u))

    def test_eval_fields_are_not_model_inputs(self):
        from gps import MODEL_INPUTS
        for key in ["y", "edge_y", "revealed", "hops", "cut_off", "cue_first", "alive_dist", "unit", "sim_seed"]:
            self.assertNotIn(key, MODEL_INPUTS)

    def test_fast_cue_equals_cue_path(self):
        for s in range(10, 20):
            r = simulate(self.g, s)
            fast = first_cue_steps(self.g, r)
            slow = {i: cue_path(self.g, r, i)[1] for i in self.g if r["y"][i] == 1}
            self.assertEqual(fast, slow)

    def test_isolated_memories(self):
        isolated = [i for i in self.g if self.g.degree(i) == 0]
        self.assertEqual(len(isolated), 2)
        for i in self.g:
            self.assertEqual(self.base.x[i, ISOLATED_COL].item(), float(i in isolated))
        for i in isolated:
            self.assertEqual(self.base.pe[i].abs().sum().item(), 0.0)
        linked = [i for i in self.g if self.g.degree(i) > 0]
        self.assertTrue((self.base.pe[linked, 1] > 0).all())  # 2 steps out and back is always possible

    def test_make_patients_is_deterministic(self):
        a = make_patients(self.g, [3, 5], self.base)
        b = make_patients(self.g, [3, 5])
        for p, q in zip(a, b):
            for key in FIXED + ["obs", "y", "edge_y", "revealed", "hops", "cut_off", "cue_first", "alive_dist", "unit"]:
                self.assertTrue(torch.equal(p[key], q[key]), key)
            self.assertEqual(p.sim_seed, q.sim_seed)


if __name__ == "__main__":
    unittest.main()
