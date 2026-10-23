"""Tests for the damage simulator, on small hand-made graphs. Run from the main folder: python -m unittest discover tests"""
import os
import sys
import unittest

import networkx as nx

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from simulate import DEFAULTS, cue_path, simulate, split_seeds, units


def chain(n, sessions=None):
    """Memories 0 - 1 - ... - n-1 in a line; memory i is from session i + 1 unless given."""
    g = nx.path_graph(n)
    for i in g:
        g.nodes[i]["session"] = sessions[i] if sessions else i + 1
    return g


def grid(rows=6, cols=6):
    g = nx.convert_node_labels_to_integers(nx.grid_2d_graph(rows, cols))
    for i in g:
        g.nodes[i]["session"] = i // cols + 1
    return g


class Determinism(unittest.TestCase):
    def test_same_seed_same_run(self):
        g = grid()
        self.assertEqual(simulate(g, 3), simulate(g, 3))

    def test_other_seed_other_run(self):
        g = grid()
        self.assertNotEqual(simulate(g, 3)["y"], simulate(g, 4)["y"])

    def test_unknown_setting_is_an_error(self):
        with self.assertRaises(ValueError):
            simulate(grid(), 0, p_eras=0.5)


class Rules(unittest.TestCase):
    def test_seeds_are_the_newest_third(self):
        g = chain(9)
        r = simulate(g, 0, p_spread=0)
        self.assertEqual({i for i in g if r["state"][i] != "strong"}, {6, 7, 8})

    def test_random_seeds_are_not_always_the_newest(self):
        g = chain(30)
        newest = set(range(20, 30))
        picked = [{i for i, c in simulate(g, s, seeds_by="random", p_spread=0)["cause"].items() if c != "none"}
                  for s in range(5)]
        self.assertTrue(any(p != newest for p in picked))

    def test_erased_memories_are_lost_and_their_links_broken(self):
        g = chain(9)
        r = simulate(g, 0, p_erase=1, p_spread=0)
        for i in (6, 7, 8):
            self.assertEqual(r["y"][i], 2)
        self.assertEqual([r["edge_y"][(i, i + 1)] for i in range(5, 8)], [0, 0, 0])
        self.assertEqual([r["edge_y"][(i, i + 1)] for i in range(5)], [1, 1, 1, 1, 1])

    def test_hard_to_reach_needs_a_chain_to_an_accessible_memory(self):
        """Seeds 6-8 weak, no links break: every seed is reachable, one step further each time."""
        g = chain(9)
        r = simulate(g, 0, p_erase=0, p_spread=0, p_break=0)
        self.assertEqual([r["y"][i] for i in (6, 7, 8)], [1, 1, 1])
        self.assertEqual([r["hops"][i] for i in (6, 7, 8)], [1, 2, 3])

    def test_cue_path_walks_to_the_nearest_accessible_memory(self):
        g = chain(9)
        r = simulate(g, 0, p_erase=0, p_spread=0, p_break=0)
        self.assertEqual(cue_path(g, r, 8), [8, 7, 6, 5])
        self.assertIsNone(cue_path(g, r, 2))  # accessible: no hint needed

    def test_weak_and_cut_off_is_lost(self):
        """Seeds 6-8 weak, every link touching them breaks: nothing reaches them."""
        g = chain(9)
        r = simulate(g, 0, p_erase=0, p_spread=0, p_break=1)
        self.assertEqual([r["y"][i] for i in (6, 7, 8)], [2, 2, 2])
        self.assertEqual([r["cause"][i] for i in (6, 7, 8)], ["cut_off"] * 3)

    def test_spread_reaches_only_direct_neighbours(self):
        g = chain(9)
        r = simulate(g, 0, p_erase=1, p_spread=1)
        self.assertEqual(r["cause"][5], "spread")
        self.assertEqual(r["state"][5], "weak")
        self.assertEqual(r["state"][4], "strong")

    def test_strong_links_always_survive(self):
        r = simulate(grid(), 1)
        for (a, b), ok in r["edge_y"].items():
            if r["state"][a] == r["state"][b] == "strong":
                self.assertEqual(ok, 1)


class RetoldGroups(unittest.TestCase):
    def test_a_retold_memory_is_as_old_as_its_first_telling(self):
        """Memory 8 is new, but it retells memory 0 (session 1), so it is not a seed."""
        g = chain(9)
        g.nodes[0]["group"] = g.nodes[8]["group"] = 0
        r = simulate(g, 0, p_spread=0)
        self.assertEqual(r["state"][8], "strong")
        self.assertEqual(r["state"][0], "strong")

    def test_tellings_share_one_fate(self):
        g = grid()
        g.nodes[30]["group"] = g.nodes[35]["group"] = g.nodes[2]["group"] = 7
        for s in range(20):
            r = simulate(g, s)
            self.assertEqual(len({r["state"][i] for i in (30, 35, 2)}), 1)
            self.assertEqual(len({r["y"][i] for i in (30, 35, 2)}), 1)

    def test_units(self):
        g = chain(4)
        g.nodes[1]["group"] = g.nodes[3]["group"] = 5
        self.assertEqual(units(g), {("memory", 0): [0], ("group", 5): [1, 3], ("memory", 2): [2]})


class AnswersAndReveal(unittest.TestCase):
    def test_reveal_share(self):
        r = simulate(grid(10, 10), 0)
        self.assertEqual(sum(r["revealed"].values()), round(DEFAULTS["reveal_frac"] * 100))

    def test_answers_are_counts_out_of_tries(self):
        r = simulate(grid(), 0)
        self.assertTrue(all(0 <= a <= DEFAULTS["tries"] for a in r["answers"].values()))

    def test_answer_rates_follow_the_label(self):
        g = grid(10, 10)
        sums = {0: [0, 0], 2: [0, 0]}
        for s in range(30):
            r = simulate(g, s)
            for i, lab in r["y"].items():
                if lab in sums:
                    sums[lab][0] += r["answers"][i]
                    sums[lab][1] += DEFAULTS["tries"]
        self.assertGreater(sums[0][0] / sums[0][1], 0.8)
        self.assertLess(sums[2][0] / sums[2][1], 0.15)


class Splits(unittest.TestCase):
    def test_runs_do_not_overlap(self):
        s = split_seeds(50)
        self.assertEqual((len(s["train"]), len(s["val"]), len(s["test"])), (30, 10, 10))
        self.assertFalse(set(s["train"]) & set(s["test"]) or set(s["val"]) & set(s["test"]))


if __name__ == "__main__":
    unittest.main()
