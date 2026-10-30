"""Tests for the damage simulator on small made-up graphs. Run from the main folder: python -m unittest discover tests"""
import os
import sys
import unittest
from types import SimpleNamespace

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import networkx as nx
import numpy as np

from simulator import CALIBRATION_SEED, Simulator, split_seeds


def graph(sessions, links=(), **extra):
    """Memories 0..n-1 with the given sessions, conversation links between the given pairs,
    and extra node attributes given as {attribute: {node: value}}."""
    g = nx.Graph(conv="test", speaker="Test")
    for node, session in enumerate(sessions):
        g.add_node(node, session=session, questions=["q"])
    for node_a, node_b in links:
        g.add_edge(node_a, node_b, types={"conversation": 1.0})
    for name, values in extra.items():
        for node, value in values.items():
            g.nodes[node][name] = value
    return g


class TestRules(unittest.TestCase):
    def test_newer_memories_get_more_seed_damage(self):
        seed = Simulator(graph([1, 5, 10]), seed_noise=0).newest_first()
        self.assertLess(seed[0], seed[1])
        self.assertLess(seed[1], seed[2])

    def test_retold_memories_get_less_damage(self):
        # 1 and 2 are both in the newest session, only 1 is retold
        sim = Simulator(graph([1, 10, 10], retold={1: True, 2: False}), seed_noise=0)
        damage = sim.spread(sim.newest_first(), sim.resistance(), 0.5)
        self.assertLess(damage[1], damage[2])

    def test_damage_leaks_to_linked_memories_only(self):
        # memories 0 and 2 are both in the first session (same seed), and only 0 is linked to the damaged 1
        sim = Simulator(graph([1, 10, 1], links=[(0, 1)]), seed_noise=0)
        seed = sim.newest_first()
        damage = sim.spread(seed, sim.resistance(), 0.5)
        self.assertGreater(damage[0], damage[2])
        self.assertAlmostEqual(damage[2], 0.5 * seed[2])

    def test_hard_to_reach_needs_a_working_cue(self):
        # 0 and 2 are equally damaged, but only 0 has a healthy neighbour to act as a cue
        sim = Simulator(graph([1, 1, 1], links=[(0, 1)]))
        labels, cue, _, _, _ = sim.cue_test(np.array([0.5, 0.0, 0.5]), 0.9)
        self.assertEqual(labels, {0: "hard", 1: "accessible", 2: "lost"})
        self.assertEqual(cue, {0: 1})

    def test_a_cue_must_lead_to_an_accessible_memory(self):
        # 0 - 1 - 2 in a line, and 3 - 4 on their own. 0 is accessible, so 1 and 2 are reached by
        # a chain, while 3 and 4 only have each other and nothing they can recall
        sim = Simulator(graph([1] * 5, links=[(0, 1), (1, 2), (3, 4)]), cue_threshold=0.1)
        labels, cue, chain, _, _ = sim.cue_test(np.array([0.0, 0.5, 0.5, 0.5, 0.5]), 0.9)
        self.assertEqual(labels, {0: "accessible", 1: "hard", 2: "hard", 3: "lost", 4: "lost"})
        self.assertEqual(cue, {1: 0, 2: 1})
        self.assertEqual(len(chain[2]), 2)

    def test_an_erased_memory_breaks_the_chain(self):
        # 0 - 1 - 2 in a line, with 1 erased, so 2 cannot be reached from 0
        sim = Simulator(graph([1] * 3, links=[(0, 1), (1, 2)]), cue_threshold=0.1)
        labels = sim.cue_test(np.array([0.0, 0.95, 0.5]), 0.9)[0]
        self.assertEqual(labels, {0: "accessible", 1: "lost", 2: "lost"})

    def test_tellings_of_a_story_share_age_damage_and_label(self):
        # 0 and 2 tell one story (first told in session 1), 1 is a normal memory from session 10
        # that is only linked to the later telling 2
        g = graph([1, 10, 10, 1], links=[(1, 2), (0, 3)], episode={0: 7, 2: 7})
        sim = Simulator(g, seed_noise=0)
        seed = sim.newest_first()
        self.assertAlmostEqual(seed[0], seed[2])
        self.assertLess(seed[2], seed[1])
        damage = sim.spread(seed, sim.resistance(), 0.5)
        self.assertAlmostEqual(damage[0], damage[2])
        labels = sim.cue_test(damage, 0.9)[0]
        self.assertEqual(labels[0], labels[2])

    def test_without_shared_fate_tellings_are_damaged_alone(self):
        g = graph([1, 10, 10, 1], links=[(1, 2), (0, 3)], episode={0: 7, 2: 7})
        sim = Simulator(g, seed_noise=0, shared_fate=False)
        seed = sim.newest_first()
        self.assertLess(seed[0], seed[2])


class TestLinkWeights(unittest.TestCase):
    def test_term_weights_are_spread_by_rank(self):
        # four term links, one far higher than the rest: by rank they are still spread evenly
        g = nx.Graph(conv="test", speaker="Test")
        for node_a, node_b, value in [(0, 1, 2.0), (1, 2, 3.0), (2, 3, 4.0), (3, 4, 100.0)]:
            g.add_edge(node_a, node_b, types={"term": value})
        weights = Simulator.combine_link_types(SimpleNamespace(g=g, max_cue=0.9))
        self.assertAlmostEqual(weights[0, 1], 0.5)
        self.assertAlmostEqual(weights[1, 2], 0.5 + 0.4 / 3)
        self.assertAlmostEqual(weights[2, 3], 0.5 + 0.8 / 3)
        self.assertAlmostEqual(weights[3, 4], 0.9)

    def test_no_link_type_is_certain(self):
        # a conversation link alone is capped at max_cue, two types together come closer to 1
        g = nx.Graph(conv="test", speaker="Test")
        g.add_edge(0, 1, types={"conversation": 1.0})
        g.add_edge(1, 2, types={"conversation": 1.0, "topic": 0.6})
        weights = Simulator.combine_link_types(SimpleNamespace(g=g, max_cue=0.9))
        self.assertAlmostEqual(weights[0, 1], 0.9)
        self.assertAlmostEqual(weights[1, 2], 1 - 0.1 * 0.4)


class TestCalibration(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(0)
        self.g = nx.connected_watts_strogatz_graph(120, 6, 0.2, seed=0)
        for node in self.g.nodes:
            self.g.nodes[node].update(session=int(rng.integers(1, 30)), questions=["q"])
        for node_a, node_b in self.g.edges:
            self.g[node_a][node_b]["types"] = {"topic": float(rng.uniform(0.5, 1.0))}

    def test_labels_hit_the_severity_shares_on_average(self):
        sim = Simulator(self.g)
        for severity, targets in [("medium", (0.5, 0.3, 0.2)), ("severe", (0.3, 0.3, 0.4))]:
            runs = [sim.run(severity, seed).label_shares for seed in range(10)]
            for label, target in zip(("accessible", "hard", "lost"), targets):
                mean = np.mean([shares[label] for shares in runs])
                self.assertAlmostEqual(mean, target, delta=0.05, msg=f"{severity} {label}")

    def test_runs_of_one_severity_differ(self):
        sim = Simulator(self.g)
        accessible = {sim.run("medium", seed).label_shares["accessible"] for seed in range(10)}
        self.assertGreater(len(accessible), 1)

    def test_calibrate_each_run_hits_the_shares_exactly(self):
        sim = Simulator(self.g, calibrate_each_run=True)
        got = sim.run("severe", seed=1).label_shares
        for label, target in zip(("accessible", "hard", "lost"), (0.3, 0.3, 0.4)):
            self.assertAlmostEqual(got[label], target, delta=0.05, msg=label)

    def test_every_link_gets_a_label_that_matches_the_broken_links(self):
        run = Simulator(self.g).run("medium", seed=0)
        self.assertEqual(set(run.link_labels), {tuple(sorted(link)) for link in self.g.edges})
        broken = {tuple(sorted(link)) for link in run.broken}
        for link, label in run.link_labels.items():
            self.assertEqual(label, "broken" if link in broken else "working")
        self.assertIn("working", run.link_labels.values())
        self.assertIn("broken", run.link_labels.values())

    def test_same_seed_gives_the_same_run(self):
        sim = Simulator(self.g)
        first = sim.run("mild", seed=3)
        sim.run("severe", seed=4)
        self.assertEqual(first.labels, sim.run("mild", seed=3).labels)
        self.assertEqual(first.labels, Simulator(self.g).run("mild", seed=3).labels)
        self.assertEqual(first.link_labels, sim.run("mild", seed=3).link_labels)


class TestRunsAndTries(unittest.TestCase):
    def setUp(self):
        # a small-world graph where only the even memories have a question
        rng = np.random.default_rng(0)
        self.g = nx.connected_watts_strogatz_graph(120, 6, 0.2, seed=0)
        for node in self.g.nodes:
            self.g.nodes[node].update(session=int(rng.integers(1, 30)),
                                      questions=["q"] if node % 2 == 0 else [])
        for node_a, node_b in self.g.edges:
            self.g[node_a][node_b]["types"] = {"topic": float(rng.uniform(0.5, 1.0))}
        self.sim = Simulator(self.g)

    def test_other_seed_gives_another_run(self):
        self.assertNotEqual(self.sim.run("medium", 0).labels, self.sim.run("medium", 1).labels)

    def test_random_control_moves_the_damage(self):
        realistic = self.sim.run("medium", 0).damage
        shuffled = Simulator(self.g, shuffle_damage=True).run("medium", 0).damage
        self.assertNotEqual(realistic, shuffled)
        self.assertAlmostEqual(sorted(realistic.values()), sorted(shuffled.values()))

    def test_only_memories_with_a_question_get_tries(self):
        run = self.sim.run("medium", 0)
        self.assertEqual(len(run.observed), round(0.2 * 120))
        self.assertTrue(all(node % 2 == 0 for node in run.observed))
        self.assertEqual(set(run.tries), set(run.observed))
        self.assertTrue(all(len(tries) == 5 for tries in run.tries.values()))

    def test_tries_follow_the_label(self):
        # over many runs: accessible memories mostly come back without a cue, lost ones almost never
        # (tries are noisy near the thresholds, so a memory just past one sometimes still comes back)
        results = {label: [] for label in ("accessible", "hard", "lost")}
        for seed in range(10):
            run = self.sim.run("medium", seed)
            for node, tries in run.tries.items():
                results[run.labels[node]] += tries
        share = lambda label, result: results[label].count(result) / len(results[label])
        self.assertGreater(share("accessible", "free_recall"), 0.5)
        self.assertGreater(share("lost", "no_recall"), 0.95)
        self.assertGreater(share("hard", "cued_recall"), share("lost", "cued_recall"))

    def test_the_hint_changes_only_the_tries(self):
        healthy = self.sim.run("medium", 0)
        best = Simulator(self.g, hint="best").run("medium", 0)
        self.assertEqual(healthy.labels, best.labels)
        self.assertEqual(healthy.observed, best.observed)
        self.assertNotEqual(healthy.tries, best.tries)

    def test_an_unknown_hint_is_refused(self):
        with self.assertRaises(ValueError):
            Simulator(self.g, hint="oracle")


class TestCarerHint(unittest.TestCase):
    def setUp(self):
        # memory 0 is strongly linked to 1 (two types, weight 0.99) and weakly to 2 (0.6), and 3 hangs
        # off 1 (0.9)
        self.g = graph([1, 1, 1, 1])
        self.g.add_edge(0, 1, types={"conversation": 1.0, "topic": 0.9})
        self.g.add_edge(0, 2, types={"topic": 0.6})
        self.g.add_edge(1, 3, types={"topic": 0.9})
        self.sim = Simulator(self.g, cue_threshold=0.1)

    def carer_cue(self, damage, node):
        """The labels and cues of one damage, and the chance that the carer's hint brings node back."""
        labels, cue, chain, strength, _ = self.sim.cue_test(np.array(damage), 0.9)
        return labels, cue, self.sim.carer_cue(node, dict(enumerate(damage)), strength, chain, cue, 0.9)

    def test_the_hint_is_the_strongest_healthy_link(self):
        self.assertEqual(self.sim.hint_of, {0: 1, 1: 0, 2: 0, 3: 1})

    def test_the_hint_skips_tellings_of_the_same_story(self):
        # 0 and 1 tell the same story, so 0's hint is 2, even though its link to 1 is stronger
        g = graph([1, 1, 1], episode={0: 5, 1: 5})
        g.add_edge(0, 1, types={"conversation": 1.0})
        g.add_edge(0, 2, types={"topic": 0.6})
        self.assertEqual(Simulator(g).hint_of[0], 2)

    def test_an_accessible_hint_with_a_working_link_brings_it_back(self):
        labels, _, chance = self.carer_cue([0.5, 0.0, 0.5, 0.5], 0)
        self.assertEqual(labels[0], "hard")
        self.assertGreater(chance, 0.99)

    def test_a_lost_hint_does_not_help_even_when_another_cue_works(self):
        # 1 is erased, so the hidden best chain of 0 goes through 2, but the carer still picks 1
        labels, cue, chance = self.carer_cue([0.5, 0.95, 0.0, 0.0], 0)
        self.assertEqual((labels[0], cue[0]), ("hard", 2))
        self.assertEqual(chance, 0.0)

    def test_a_hard_hint_helps_only_through_its_own_chain(self):
        # 2 is accessible, and 0, 1 and 3 are hard in a line 2 - 0 - 1 - 3
        labels, cue, chance_3 = self.carer_cue([0.5, 0.5, 0.0, 0.5], 3)
        self.assertEqual(cue, {0: 2, 1: 0, 3: 1})
        self.assertGreater(chance_3, 0.5)
        # 0's hint is 1, whose chain runs back through 0 itself, so it cannot help 0
        _, _, chance_0 = self.carer_cue([0.5, 0.5, 0.0, 0.5], 0)
        self.assertEqual(chance_0, 0.0)


class TestSplit(unittest.TestCase):
    def test_patients_are_split_without_overlap(self):
        split = split_seeds(50)
        self.assertEqual(split["train"], list(range(0, 30)))
        self.assertEqual(split["val"], list(range(30, 40)))
        self.assertEqual(split["test"], list(range(40, 50)))

    def test_calibration_seeds_are_never_used_for_patients(self):
        with self.assertRaises(ValueError):
            split_seeds(10, first=CALIBRATION_SEED - 5)


if __name__ == "__main__":
    unittest.main()