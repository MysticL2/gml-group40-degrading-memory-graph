"""Damage simulator that damages a person's healthy memory graph and also returns what the model can
see. One class is defined, Simulator, to make it easy to configure and run the sim. Each rule is
informed by literature.

- rule 1: the later the session a memory comes from, the more damage it starts with
- shared fate: the tellings of one story (an important episode) act as one memory, as old as its
  first telling, with one damage and one label
- rule 2: retold and significant memories (and musical or emotional ones, if switched on) are tougher
- rule 3: damage leaks to linked memories for a few rounds and only ever grows
- rule 4: recall without any cue first (free recall), then with a cue: a memory is hard to reach
  when a chain of working links leads to an accessible memory, otherwise lost

Each run gives a label per memory (task 1) and a label per link, working or broken (task 2).

You can configure the sim with the settings of the Simulator constructor. The values were picked by
us, and the constructor's docstring gives a reason where we have one. The target label shares per
severity are picked by us too. The overall damage level and the erase threshold are not set by hand.
calibrate() picks them once per severity, so the labels hit the target shares on average. Each run
then varies around the targets, as real patients with the same severity differ.

Usage example:
    sim = Simulator(add_importance(load_graph()), leak=0.6)
    run = sim.run("medium", seed=0)
    train_runs = [sim.run(severity, seed) for seed in split_seeds(50)["train"] for severity in SEVERITY]
For more examples, look at tests/test_simulator.py.
"""
import copy
import json
import math
import os
from collections import Counter
from types import SimpleNamespace

import numpy as np

LABELS = ("accessible", "hard", "lost")

# the label of each link, for task 2
LINK_LABELS = ("working", "broken")

# the calibration runs use seeds from here on, far from the seeds of real runs
CALIBRATION_SEED = 1_000_000

# target share of accessible, hard and lost memories per severity
SEVERITY = {
    "mild": (0.70, 0.20, 0.10),
    "medium": (0.50, 0.30, 0.20),
    "severe": (0.30, 0.30, 0.40),
}


def add_importance(g):
    """Adds the hand-reviewed important memories (analysis/important_episodes.py) to the memories.

    An episode is one event or theme, however many facts tell it. It is important because it is
    retold (told in 3+ sessions), significant (qwen3 score 4+), or both. Every telling of an episode
    is the same memory, so all of them get the same values.

    episode: id of the memory's episode, or None when it is not important
    role: "central" or "retelling", or None
    retold: True when its episode is retold
    mentions: in how many sessions its episode is told, 1 when it is not important. A carer knows
        which stories a person keeps repeating, so the model may see this (from Branch 1's retold.py)
    significance: the highest qwen3 score (1 to 5) in its episode when the episode is significant,
        otherwise 1, so only reviewed memories get toughness from significance
    """
    # this person's reviewed episodes and qwen3 scores
    name = f"{g.graph['conv']}_{g.graph['speaker']}"
    with open(os.path.join("outputs", "important_memories", f"{name}_episodes.json"), encoding="utf-8") as f:
        episodes = json.load(f)["episodes"]
    with open(os.path.join("outputs", "significance_qwen3", f"{name}.json"), encoding="utf-8") as f:
        scores = json.load(f)

    # every memory starts as not important
    for node in g.nodes:
        g.nodes[node].update(episode=None, role=None, retold=False, mentions=1, significance=1)

    # the memories of each episode share its values
    for episode in episodes:
        members = [memory["id"] for memory in episode["memories"]]
        retold = episode["why"] in ("retold", "both")
        significance = 1
        if episode["why"] in ("significant", "both"):
            significance = max(scores[str(node)]["score"] for node in members)
        for memory in episode["memories"]:
            g.nodes[memory["id"]].update(episode=episode["episode"], role=memory["role"], retold=retold,
                                         mentions=len(set(episode["sessions"])),
                                         significance=significance)
    return g


def split_seeds(n_runs, fractions=(0.6, 0.2, 0.2), first=0):
    """Splits the seeds into train, val and test patients, as {"train": [...], "val": [...],
    "test": [...]}. One seed is one simulated patient, so the model is tested on patients it never
    saw in training.

    Run every seed at every severity: the same seed at mild, medium and severe is the same patient
    at a later stage (the same starting damage, scaled up), so all of a patient's runs stay in one
    split. Example: split_seeds(50) gives patients 0-29 to train, 30-39 to check during training
    (val) and 40-49 to test.
    """
    if first + n_runs > CALIBRATION_SEED:
        raise ValueError(f"seeds from {CALIBRATION_SEED} on are kept for calibration")
    seeds = list(range(first, first + n_runs))
    n_train = round(fractions[0] * n_runs)
    n_val = round(fractions[1] * n_runs)
    return {"train": seeds[:n_train], "val": seeds[n_train:n_train + n_val],
            "test": seeds[n_train + n_val:]}


def label_shares(labels):
    """The share of memories with each label, for example:
    {"accessible": 0.5, "hard": 0.3, "lost": 0.2}."""
    counts = Counter(labels.values())
    return {label: counts[label] / len(labels) for label in LABELS}


class Simulator:
    def __init__(
            self,
            g,
            # Rule 1
            recency_floor=0.1,
            seed_noise=0.5,
            # Rule 2
            t_retold=0.3,
            t_significance=0.1,
            t_musical=0.0,
            t_emotional=0.0,
            t_max=0.9,
            # Shared fate
            shared_fate=True,
            # Rule 3
            max_cue=0.9,
            rounds=5,
            leak=0.3,
            # Rule 4
            free_recall_threshold=0.6,
            cue_threshold=0.2,
            # Recall tries
            observed=0.2,
            tries=5,
            try_noise=0.05,
            hint="healthy",
            # Calibration
            calibrate_each_run=False,
            calibration_runs=20,
            # Random control
            shuffle_damage=False
        ):
        """
        Rule 1, memories from later sessions start with more damage (Ribot, Stramba-Badiale et al.):
        recency_floor: damage in the first session, above 0 so old memories can get damage too.
            At 0.1 old normal memories are lost less than newer important ones, so age matters
            more than importance. At 0.3 and 0.5 that order flipped. See
            analysis/compare_settings.py
        seed_noise: how much the starting damage differs between runs. At 0.5 two runs agree on
            about 70% of labels, at 0.2 it was 86% and runs were too alike

        Rule 2, tougher memories keep less of the damage that reaches them:
        t_retold: toughness of retold memories, since memories recalled often hold up better
            (Müller et al.)
        t_significance: toughness from the significance score, weak since emotion helps memory in
            some studies and hurts it in others (De Vita et al.)
        t_musical: toughness of musical memories, off since the sources disagree and are about
            songs, not life memories tied to music. "musical memory is surprisingly robust"
            (Jacobsen et al.) but "explicit musical memory, or the recognition of familiar or
            unfamiliar melodies, is typically impaired" (Baird and Samson)
        t_emotional: toughness of emotional memories, off since significance already covers this
        t_max: highest toughness, below 1 so no memory is immune

        Shared fate, one story told several times is one memory in the brain, not several:
        shared_fate: when True, the tellings of an episode (add_importance) start as old as the
            first telling, share one damage, and are cued by the best link of any telling, so they
            always get the same label. Off, each telling is damaged on its own and the same story
            could be remembered and lost at once

        Rule 3, damage leaks to linked memories (Raj et al.):
        max_cue: highest chance one link type brings up the other memory, below 1 so no single
            type makes a link certain. Our own choice, so only links with several types get near 1
        rounds: how many rounds the damage leaks
        leak: share of the neighbours' damage a memory takes on each round

        Rule 4, free recall first, then a cue (Tulving and Pearlstone, Grober and Buschke):
        free_recall_threshold: strength (1 - damage) a memory needs to come back without a cue
        cue_threshold: strength a link needs to work as a cue, the strongest working link is used

        Recall tries, which the model gets to see:
        observed: share of memories that get tries, only ones with a question (midterm plan 1 in 5)
        tries: tries per observed memory (midterm plan 5)
        try_noise: how gradually a try's chance of working changes around the thresholds, smaller
            is sharper. At 0.05 accessible memories come back freely in about 83% of tries, close
            to the 90% in our midterm plan. At 0.1 the tries were much noisier
        hint: which memory the carer gives as a hint when free recall fails. "healthy": the memory
            with the strongest link on the healthy map, outside the memory's own story, since a
            carer cannot see which links still work. "best": the first step of the memory's hidden
            best chain, which no carer could know (the first merged version, kept to compare)

        Calibration, the damage level and erase threshold that give a severity's target shares:
        calibrate_each_run: when False, they are picked once per severity so the targets are hit
            on average, and runs vary around them, as real patients do. When True, every run hits
            the targets exactly, so every run has the same label shares, which a model could learn
        calibration_runs: how many runs the targets are averaged over

        shuffle_damage: this is for the random control, it shuffles the final damage across
            memories before the cue test, to check if realistic damage is easier by construction
        """
        # store the settings
        self.recency_floor = recency_floor
        self.seed_noise = seed_noise
        self.t_retold = t_retold
        self.t_significance = t_significance
        self.t_musical = t_musical
        self.t_emotional = t_emotional
        self.t_max = t_max
        self.shared_fate = shared_fate
        self.max_cue = max_cue
        self.rounds = rounds
        self.leak = leak
        self.free_recall_threshold = free_recall_threshold
        self.cue_threshold = cue_threshold
        self.observed = observed
        self.tries = tries
        self.try_noise = try_noise
        if hint not in ("healthy", "best"):
            raise ValueError(f"hint must be 'healthy' or 'best', not {hint!r}")
        self.hint = hint
        self.calibrate_each_run = calibrate_each_run
        self.calibration_runs = calibration_runs
        self.shuffle_damage = shuffle_damage

        # the level and erase threshold of each severity, picked the first time it is run
        self.setups = {}

        # store the graph, its link weights and a random generator (run() reseeds it)
        self.g = g
        self.rng = np.random.default_rng(0)
        self.weights = self.combine_link_types()

        # each memory's story: the memories of its episode, or only itself
        self.story = self.stories()

        # the hint a carer gives each memory: the memory with the strongest healthy link outside its
        # story, the higher id when two are equal, or None when it has no such link
        self.hint_of = {}
        for node in self.g.nodes:
            links = [(self.weights.get((node, neighbour), self.weights.get((neighbour, node))), neighbour)
                     for neighbour in self.g.neighbors(node) if neighbour not in self.story[node]]
            self.hint_of[node] = max(links, default=(0.0, None))[1]

        # build the matrix that gives every memory its story's average damage
        position = {node: index for index, node in enumerate(self.g.nodes)}
        self.position = position
        self.story_average = np.zeros((len(self.g), len(self.g)))
        for node, members in self.story.items():
            for member in members:
                self.story_average[position[node], position[member]] = 1 / len(members)

        # build the matrix that averages over a memory's neighbours, weighted by link weight
        self.neighbour_average = self.neighbour_matrix(self.weights)

    def run(self, severity="medium", seed=0):
        """One damage run with the given severity (mild, medium or severe) and random seed.

        Returns an object with these attributes:
            labels: label per memory (accessible, hard or lost), for task 1
            link_labels: label per link, "working" or "broken", for task 2. Each link is a pair
                (smaller node, larger node). A link is broken when its strength fell below
                cue_threshold or one of its memories is erased
            cue: for each hard memory, the neighbour whose link is the cue to try, the first step
                of the shortest chain of working links to an accessible memory
            hops: for each hard memory, the number of links in that chain
            observed: the memories that got recall tries
            tries: the tries per observed memory, each "free_recall" (came back without a cue),
                "cued_recall" (came back with the cue) or "no_recall" (did not come back)
            damage: final damage per memory
            seed_damage: starting damage per memory from rule 1, before toughness and spread
            toughness: toughness per memory
            strength: strength per link after the damage
            broken: the links whose strength fell below cue_threshold or that touch an erased
                memory
            label_shares: share of memories with each label
            severity, level, erase_threshold: how this run was set up
        """
        # rule 2
        toughness = self.resistance()

        # the level and erase threshold of this severity, picked once (this reseeds the generator)
        if not self.calibrate_each_run:
            level, erase_threshold = self.severity_setup(severity, toughness)

        # reseed
        self.rng = np.random.default_rng(seed)

        # rule 1
        seed_damage = self.newest_first()

        # or pick them for this run, so it hits the targets exactly
        if self.calibrate_each_run:
            level, erase_threshold = self.calibrate([seed_damage], toughness, SEVERITY[severity])

        # rule 3, optionally shuffle the damage for the random control
        damage = self.spread(seed_damage, toughness, level)
        if self.shuffle_damage:
            damage = self.rng.permutation(damage)

        # rule 4
        labels, cue, chain, strength, broken = self.cue_test(damage, erase_threshold)

        # recall tries
        observed, tries = self.recall_tries(damage, strength, chain, cue, broken, erase_threshold)

        return SimpleNamespace(
            severity=severity,
            level=level,
            erase_threshold=erase_threshold,
            damage=dict(zip(self.g.nodes, damage)),
            seed_damage=dict(zip(self.g.nodes, seed_damage)),
            toughness=dict(zip(self.g.nodes, toughness)),
            labels=labels,
            link_labels={tuple(sorted(link)): "broken" if link in broken else "working"
                         for link in strength},
            cue=cue,
            hops={node: len(links) for node, links in chain.items()},
            strength=strength,
            broken=broken,
            observed=observed,
            tries=tries,
            label_shares=label_shares(labels)
        )

    def labels_without(self, run, links):
        """The labels of the patient of run on a map without the given links, for scoring
        explanations (src/explain_truth.py).

        Only the map changes: the seed damage, toughness, damage level and erase threshold stay those
        of run, and rules 3 and 4 run again on the map without the links. Removing no links gives
        run.labels back. Not possible for the random control, since its shuffle can't be repeated.
        """
        if self.shuffle_damage:
            raise ValueError("labels_without needs realistic damage, not shuffle_damage")
        removed = {frozenset(link) for link in links}

        # a copy of the simulator on the map without the links, sharing everything else
        smaller = copy.copy(self)
        smaller.g = self.g.copy()
        smaller.g.remove_edges_from(tuple(link) for link in removed)
        smaller.weights = {link: weight for link, weight in self.weights.items()
                           if frozenset(link) not in removed}
        smaller.neighbour_average = self.neighbour_matrix(smaller.weights)

        # rules 3 and 4 again, from the same starting damage
        seed_damage = np.array([run.seed_damage[node] for node in self.g.nodes])
        toughness = np.array([run.toughness[node] for node in self.g.nodes])
        damage = smaller.spread(seed_damage, toughness, run.level)
        return smaller.cue_test(damage, run.erase_threshold)[0]

    def stories(self):
        """Each memory's story, as {node: [nodes]}: all memories of its episode when shared_fate is
        on and it has one, otherwise only the memory itself."""
        # every memory starts as a story of its own
        story = {node: [node] for node in self.g.nodes}
        if not self.shared_fate:
            return story

        # the memories of one episode share one story
        episodes = {}
        for node in self.g.nodes:
            episode = self.g.nodes[node].get("episode")
            if episode is not None:
                episodes.setdefault(episode, []).append(node)
        for members in episodes.values():
            for node in members:
                story[node] = members
        return story

    def combine_link_types(self):
        """One weight per link from 0.5 to 1, for how strongly the two memories are associated.

        Each type's value is the chance that one memory brings up the other through that type,
        capped at max_cue so no single type is certain. The weight is the chance that at least one
        type does, taking the types as independent.

        Term weights are turned into a chance by their rank, from 0.5 for the lowest to max_cue for
        the highest, evenly spread, so each healthy link is a cue. By rank and not by size, since a
        few very high term weights would otherwise push all the others down to about 0.5. Equal
        term weights get the same chance.
        """
        # every link as (node_a, node_b, types), with types like {"topic": 0.63, "term": 3.5}
        edges = self.g.edges(data="types")

        # turn the term weights into 0.5 to max_cue by rank, the middle rank when weights are equal
        terms = np.sort([types["term"] for _, _, types in edges if "term" in types])

        def scale_term(value):
            below = np.searchsorted(terms, value, side="left")
            equal = np.searchsorted(terms, value, side="right") - below
            rank = (below + (equal - 1) / 2) / max(len(terms) - 1, 1)
            return 0.5 + (self.max_cue - 0.5) * rank

        # combine the types into the chance that at least one brings up the other memory
        weights = {}
        for node_a, node_b, types in edges:
            # the chance that one memory brings up the other through each type, capped at max_cue
            chances = {kind: min(chance, self.max_cue) for kind, chance in types.items()}
            if "term" in chances:
                chances["term"] = scale_term(types["term"])

            # the chance that no type brings it up, the weight is 1 minus that
            none_brings_up = math.prod(1 - chance for chance in chances.values())
            weights[node_a, node_b] = 1 - none_brings_up
        return weights

    def neighbour_matrix(self, weights):
        """The matrix that averages over a memory's neighbours, weighted by link weight. Each row
        sums to 1, and a memory without links keeps a row of zeros."""
        matrix = np.zeros((len(self.g), len(self.g)))
        for (node_a, node_b), weight in weights.items():
            matrix[self.position[node_a], self.position[node_b]] = weight
            matrix[self.position[node_b], self.position[node_a]] = weight

        # divide each row by its total so it sums to 1
        totals = matrix.sum(axis=1, keepdims=True)
        totals[totals == 0] = 1
        return matrix / totals

    def newest_first(self):
        """Rule 1: seed damage between 0 and 1, from recency_floor in the first session up to 1 in
        the last, with noise."""
        # each memory's session, which for a story is the session of its first telling
        sessions = np.array([min(self.g.nodes[member]["session"] for member in self.story[node])
                             for node in self.g.nodes], dtype=float)

        # where each memory's session lies, from 0 for the first session to 1 for the last (all 0
        # when there is only one session)
        position = (sessions - sessions.min()) / max(sessions.max() - sessions.min(), 1.0)

        # seed damage rises evenly from recency_floor in the first session to 1 in the last
        seed_damage = self.recency_floor + (1 - self.recency_floor) * position

        # add noise, so runs differ, and give every telling of a story the noise of its first member
        noise = self.rng.normal(0, self.seed_noise, len(self.g))
        noise = noise[[self.position[self.story[node][0]] for node in self.g.nodes]]
        seed_damage *= np.exp(noise)
        return np.clip(seed_damage, 0, 1)

    def resistance(self):
        """Rule 2: toughness between 0 and t_max. Damage that reaches a memory is scaled by
        (1 - toughness)."""
        # add up the toughness from each source
        toughness = []
        for _, attributes in self.g.nodes(data=True):
            # significance runs from 1 to 5, which gives 0 for a 1 and all of t_significance for a 5
            total = self.t_significance * (attributes.get("significance", 1) - 1) / 4
            if attributes.get("retold"):
                total += self.t_retold
            if attributes.get("label") == "musical":
                total += self.t_musical
            if attributes.get("label") == "emotional":
                total += self.t_emotional
            toughness.append(total)

        # cap the toughness at t_max, so no memory is immune
        return np.clip(np.array(toughness, dtype=float), 0, self.t_max)

    def spread(self, seed_damage, toughness, level):
        """Rule 3: starts from the seed damage, then every round each memory takes on part of its
        neighbours' damage.

        The part is a weighted average over its links, scaled by leak and its own toughness. Damage
        only grows and stays between 0 and 1. With shared fate, the tellings of a story share the
        average of the damage that reaches them, so a story takes damage through all its tellings.
        """
        # start from the seed damage, scaled by the damage level and lowered by toughness
        damage = self.story_average @ np.clip(level * (1 - toughness) * seed_damage, 0, 1)

        # each round, every memory takes on leak times its neighbours' average damage, lowered by
        # its toughness
        for _ in range(self.rounds):
            leaked_in = self.leak * (1 - toughness) * (self.neighbour_average @ damage)
            damage = np.clip(self.story_average @ (damage + leaked_in), 0, 1)
        return damage

    def story_link(self, node, strength, broken=()):
        """The strongest working link from any telling of node's story to a memory outside the
        story, as (strength, neighbour), or (0.0, None) when there is none. Without shared fate this
        is just the memory's own strongest working link."""
        members = self.story[node]
        links = []
        for member in members:
            for neighbour in self.g.neighbors(member):
                if neighbour in members:
                    continue
                link = (member, neighbour) if (member, neighbour) in strength else (neighbour, member)
                if link not in broken:
                    links.append((strength[link], neighbour))
        return max(links, default=(0.0, None))

    def cue_test(self, damage, erase_threshold):
        """Rule 4: labels from free recall first, then a chain of working links as a cue.

        accessible: not erased, and strength (1 - damage) of at least free_recall_threshold
        hard: not accessible and not erased, but a chain of working links leads to an accessible
            memory. A cue only helps when it leads back to something the person can still recall
        lost: erased (damage of at least erase_threshold), or no chain of working links leads to an
            accessible memory

        A link's strength is its weight times (1 - damage) at both ends. Below cue_threshold, or
        touching an erased memory, the link is broken. The cue of a hard memory is the first step
        of its shortest chain, picking the strongest link when chains are equally short. With
        shared fate, the tellings of a story are one memory, so a chain to any telling counts.

        Returns (labels, cue, chain, strength, broken), where chain gives the strengths of the
        links from each hard memory to the accessible memory, the cue's link first.
        """
        # compute the link strengths after the damage
        damage_of = dict(zip(self.g.nodes, damage))
        erased = {node for node in self.g.nodes if damage_of[node] >= erase_threshold}
        strength = {}
        for (node_a, node_b), weight in self.weights.items():
            intact_a = 1 - damage_of[node_a]
            intact_b = 1 - damage_of[node_b]
            strength[node_a, node_b] = weight * intact_a * intact_b

        # a link is broken when it is too weak, or when one of its memories is erased
        broken = {(node_a, node_b) for (node_a, node_b), value in strength.items()
                  if value < self.cue_threshold or node_a in erased or node_b in erased}

        # the accessible memories come back without a cue
        labels = {}
        for node in self.g.nodes:
            if node in erased:
                labels[node] = "lost"
            elif 1 - damage_of[node] >= self.free_recall_threshold:
                labels[node] = "accessible"

        # walk outwards from the accessible memories over working links, one step at a time, so
        # each memory is reached by its shortest chain. Tellings of a story are reached together
        cue, chain = {}, {}
        reached = {node for node in labels if labels[node] == "accessible"}
        step = set(reached)
        while step:
            # every memory one step further, with the best link from this step to it
            found = {}
            for node in step:
                for neighbour in self.g.neighbors(node):
                    link = (node, neighbour) if (node, neighbour) in strength else (neighbour, node)
                    if neighbour in reached or link in broken:
                        continue
                    if strength[link] > found.get(neighbour, (0.0, None))[0]:
                        found[neighbour] = (strength[link], node)

            # the reached memories are hard, and so are the other tellings of their story
            step = set()
            for node, (value, came_from) in found.items():
                for member in self.story[node]:
                    if member in reached or member in erased:
                        continue
                    labels[member] = "hard"
                    cue[member] = came_from
                    chain[member] = [value] + chain.get(came_from, [])
                    reached.add(member)
                    step.add(member)

        # memories that no chain reaches are lost
        for node in self.g.nodes:
            labels.setdefault(node, "lost")
        return labels, cue, chain, strength, broken

    def try_chance(self, margin):
        """The chance that a try works, which rises from 0 to 1 as the margin above a threshold
        grows."""
        return 1 / (1 + np.exp(-margin / self.try_noise))

    def carer_cue(self, node, damage_of, strength, chain, cue, erase_threshold):
        """The chance that the carer's hint (hint_of) brings node back. As for the labels, a hint
        only helps when it leads back to something the person can still recall: its link to node
        has to work, and the hint itself has to be accessible, or hard with a chain of its own that
        does not run back through node's story. A lost hint never helps."""
        hint = self.hint_of[node]
        if hint is None or damage_of[hint] >= erase_threshold:
            return 0.0
        link = (node, hint) if (node, hint) in strength else (hint, node)
        values = [strength[link]]

        # a hint that is not accessible needs its own chain to an accessible memory
        if 1 - damage_of[hint] < self.free_recall_threshold:
            if hint not in chain:
                return 0.0
            step = hint
            while step in cue:
                step = cue[step]
                if step in self.story[node]:
                    return 0.0
            values += chain[hint]
        return math.prod(self.try_chance(value - self.cue_threshold) for value in values)

    def recall_tries(self, damage, strength, chain, cue, broken, erase_threshold):
        """This is what the model gets to see: recall tries for a share of the memories that have a
        question.

        Each try is "free_recall" when the memory comes back without a cue, "cued_recall" when it
        only comes back with a cue, and "no_recall" when it does not come back. The tries use the
        same strengths as the labels, plus noise. With hint "healthy" the cue is the carer's hint
        (carer_cue). With hint "best", a hard memory's cue works when every link of its hidden chain
        works, an accessible memory can still be cued by its strongest working link, and a memory
        that no chain reaches cannot be cued. Returns (observed, tries).
        """
        # pick the observed memories among those with a question
        asked = [node for node in self.g.nodes if self.g.nodes[node].get("questions")]
        count = min(len(asked), round(self.observed * len(self.g)))
        picked = self.rng.choice(asked, size=count, replace=False)
        observed = sorted(picked.tolist())

        # the chance that a try works, which rises from 0 to 1 as the margin above a threshold grows
        sigmoid = self.try_chance

        # make the tries of each observed memory
        damage_of = dict(zip(self.g.nodes, damage))
        tries = {}
        for node in observed:
            # an erased memory is never recalled
            if damage_of[node] >= erase_threshold:
                tries[node] = ["no_recall"] * self.tries
                continue

            # the chance of free recall, and of recall with a cue
            p_free = sigmoid(1 - damage_of[node] - self.free_recall_threshold)
            if self.hint == "healthy":
                # the carer's hint, from the healthy map
                p_cue = self.carer_cue(node, damage_of, strength, chain, cue, erase_threshold)
            elif node in chain:
                # every link of the chain has to work
                p_cue = math.prod(sigmoid(value - self.cue_threshold) for value in chain[node])
            elif 1 - damage_of[node] >= self.free_recall_threshold:
                # an accessible memory, cued by its strongest working link
                best_strength, _ = self.story_link(node, strength, broken)
                p_cue = sigmoid(best_strength - self.cue_threshold)
            else:
                # no chain reaches this memory, so there is no cue
                p_cue = 0.0

            # every try goes for free recall first, then for recall with the cue
            tries[node] = []
            for _ in range(self.tries):
                if self.rng.random() < p_free:
                    tries[node].append("free_recall")
                elif self.rng.random() < p_cue:
                    tries[node].append("cued_recall")
                else:
                    tries[node].append("no_recall")
        return observed, tries

    def calibrate(self, seed_damages, toughness, targets):
        """Picks the damage level so the mean accessible share over the given seed damages hits its
        target, then the erase threshold so the mean lost share does. Erasing never touches
        accessible memories, so the second search keeps the accessible share. Returns
        (level, erase_threshold)."""
        accessible, _, lost = targets
        # each search halves its range this many times, which narrows it down to about 1e-11
        steps = 40
        # a damage level that leaves no memory accessible, so every target lies below it
        max_level = 10.0
        # damage never goes above 1, so this erase threshold erases nothing
        nothing_erased = 1.01
        # accessible memories have at most 1 - free_recall_threshold damage, so the erase
        # threshold stays above that
        lowest_erase = 1 - self.free_recall_threshold

        # the mean share of a label over the seed damages, at a damage level and erase threshold
        def mean_share(label, level, erase_threshold):
            shares = []
            for seed_damage in seed_damages:
                damage = self.spread(seed_damage, toughness, level)
                shares.append(label_shares(self.cue_test(damage, erase_threshold)[0])[label])
            return np.mean(shares)

        # search for the damage level that hits the accessible share, with nothing erased
        low, high = 0.0, max_level
        for _ in range(steps):
            level = (low + high) / 2
            if mean_share("accessible", level, nothing_erased) > accessible:
                low = level
            else:
                high = level

        # search for the erase threshold that hits the lost share, at that level
        low, high = lowest_erase, nothing_erased
        for _ in range(steps):
            erase_threshold = (low + high) / 2
            if mean_share("lost", level, erase_threshold) > lost:
                low = erase_threshold
            else:
                high = erase_threshold
        return level, erase_threshold

    def severity_setup(self, severity, toughness):
        """The damage level and erase threshold of a severity, as (level, erase_threshold), picked
        once so the label shares hit the targets on average over calibration_runs runs, and then
        kept for every run of that severity. The calibration runs use their own seeds, so they never
        match a real run."""
        if severity not in self.setups:
            seed_damages = []
            for index in range(self.calibration_runs):
                self.rng = np.random.default_rng(CALIBRATION_SEED + index)
                seed_damages.append(self.newest_first())
            self.setups[severity] = self.calibrate(seed_damages, toughness, SEVERITY[severity])
        return self.setups[severity]