"""Tests for the term links. Run from the main folder: python -m unittest discover tests"""
import math
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import numpy as np
import spacy
from spacy.tokens import Doc

import config
from terms import kept_terms, load_model, normalise, term_links, terms_in


def parse(text, names=()):
    return terms_in(load_model()(text), set(names))


def memories(n, **groups):
    """n empty memories, then put each term into its first `count` memories. e_x = entity x, c_x = concept x."""
    out = [(set(), set()) for _ in range(n)]
    for name, count in groups.items():
        kind, term = name.split("_", 1)
        for i in range(count):
            out[i][0 if kind == "e" else 1].add(term)
    return out


class Extraction(unittest.TestCase):
    def test_multi_word_entity_is_one_unit(self):
        entities, concepts = parse("Tim loves reading the Harry Potter books with his sister.", ["tim"])
        self.assertIn("harry potter", entities)
        self.assertNotIn("harry", entities)
        self.assertNotIn("potter", entities | concepts)

    def test_weekday_is_neither_entity_nor_concept(self):
        entities, concepts = parse("Calvin has a studio session on Friday.", ["calvin"])
        self.assertNotIn("friday", entities | concepts)
        self.assertIn("studio", concepts)

    def test_pottery_is_a_concept(self):
        entities, concepts = parse("Melanie took a pottery class and made a bowl for her kids.", ["melanie"])
        self.assertIn("pottery", concepts)
        self.assertEqual(entities, set())  # the speaker's own name is not an entity

    def test_plural_becomes_dictionary_form(self):
        self.assertIn("mug", parse("Tom keeps two blue mugs on the shelf.")[1])

    def test_noun_inside_a_dropped_entity_is_not_a_concept(self):
        doc = load_model()("Tim went camping in the mountains last summer.")
        summer = [t for t in doc if t.text == "summer"][0]
        self.assertEqual((summer.pos_, summer.ent_type_), ("NOUN", "DATE"))  # a noun, inside a date
        concepts = terms_in(doc, {"tim"})[1]
        self.assertNotIn("summer", concepts)
        self.assertIn("mountain", concepts)

    def test_noun_inside_a_kept_entity_is_not_a_concept(self):
        """Built by hand, so it does not depend on what the model decides."""
        words = ["Tim", "joined", "the", "Rose", "garden", "festival", "near", "a", "garden"]
        doc = Doc(spacy.blank("en").vocab, words=words,
                  pos=["PROPN", "VERB", "DET", "PROPN", "NOUN", "NOUN", "ADP", "DET", "NOUN"],
                  lemmas=[w.lower() for w in words],
                  ents=["B-PERSON", "O", "B-EVENT", "I-EVENT", "I-EVENT", "I-EVENT", "O", "O", "O"])
        entities, concepts = terms_in(doc, {"tim"})
        self.assertEqual(entities, {"rose garden festival"})
        self.assertEqual(concepts, {"garden"})  # only the one outside the entity; "festival" is masked

    def test_nationality_is_off_by_default(self):
        entities, concepts = parse("Calvin enjoyed Japanese food in Tokyo.", ["calvin"])
        self.assertIn("tokyo", entities)
        self.assertNotIn("japanese", entities | concepts)

    def test_normalise(self):
        self.assertEqual(normalise("The  Lord of the Rings"), "lord of the rings")
        self.assertEqual(normalise("Tokyo's"), "tokyo")
        self.assertEqual(normalise("'Connected LGBTQ Activists"), "connected lgbtq activists")


class Filters(unittest.TestCase):
    def test_entity_25_percent_rule(self):
        m = memories(8, e_max=2, e_boston=3)  # 2 of 8 = 25% is allowed, 3 of 8 is not
        kept = kept_terms(m, max_group_size=None)
        self.assertIn(("entity", "max"), kept)
        self.assertNotIn(("entity", "boston"), kept)
        self.assertEqual(list(term_links(m, max_group_size=None)), [(0, 1)])

    def test_concept_needs_two_memories_and_at_most_x_percent(self):
        m = memories(100, c_once=1, c_dog=10, c_family=11)
        kept = kept_terms(m, concept_max_percent=10, max_group_size=None)
        self.assertEqual(set(kept), {("concept", "dog")})
        self.assertIn(("concept", "family"), kept_terms(m, concept_max_percent=25, max_group_size=None))

    def test_max_group_size_cap(self):
        m = memories(200, c_dog=12, c_book=13)  # both under 10% of 200
        self.assertEqual(set(kept_terms(m, max_group_size=12)), {("concept", "dog")})
        self.assertEqual(len(term_links(m, max_group_size=12)), 12 * 11 // 2)
        self.assertEqual(len(term_links(m, max_group_size=None)), 13 * 12 // 2)

    def test_kind_and_weight(self):
        m = memories(40, e_sweden=2, c_necklace=3, c_dog=4)
        links = term_links(m, max_group_size=None)
        self.assertEqual(links[(0, 1)]["kind"], "both")
        self.assertEqual(links[(0, 2)]["kind"], "concept")
        self.assertEqual(sorted(links[(0, 1)]["terms"]), ["dog", "necklace", "sweden"])
        self.assertAlmostEqual(links[(0, 1)]["weight"], math.log(40 / 2) + math.log(40 / 3) + math.log(40 / 4), places=3)
        self.assertEqual(links[(0, 3)]["terms"], ["dog"])
        only_entity = term_links(memories(40, e_sweden=2), max_group_size=None)
        self.assertEqual(only_entity[(0, 1)]["kind"], "entity")

    def test_one_shared_concept_needs_similar_meaning(self):
        m = memories(40, c_photo=3, c_yoga=2, e_sweden=2)
        m[2][0].add("oslo"), m[3][0].add("oslo")
        sim = np.zeros((40, 40))
        sim[0, 2] = 0.45
        links = term_links(m, sim, similar_min=0.4, max_group_size=None)
        self.assertIn((0, 1), links)  # photo + yoga + sweden: several terms, no similarity needed
        self.assertIn((0, 2), links)  # one concept, similar enough
        self.assertNotIn((1, 2), links)  # one concept, not similar: "they only share a word"
        self.assertIn((2, 3), links)  # one entity is enough on its own
        self.assertEqual(len(term_links(m, max_group_size=None)), 4)  # without sim, every shared term links
        self.assertEqual(len(term_links(m, sim, similar_min=None, max_group_size=None)), 4)

    def test_defaults_come_from_config(self):
        m = memories(200, c_book=config.MAX_GROUP_SIZE + 1)
        self.assertEqual(term_links(m), {})


if __name__ == "__main__":
    unittest.main()
