"""Term links: two memories are linked when they share a named entity or a concept.

  entity   a name found by spaCy (a person, place, organisation, event, title or product);
           "Harry Potter" is one entity
  concept  a noun outside every name and date, as its dictionary form ("mugs" -> "mug")

One shared entity is enough for a link, and so are two shared terms. Two memories that share
only one concept must also be similar in meaning (config.TERM_SIMILAR_MIN).

All settings are in config.py.
"""
import math
import re
import sys
from collections import Counter
from itertools import combinations

import config

nlp = None  # the spaCy model, loaded the first time it is needed
parsed = {}  # (conversation, speaker, exclude names) -> the result of extract()


def load_model():
    global nlp
    if nlp is None:
        import spacy
        try:
            nlp = spacy.load(config.SPACY_MODEL)
        except OSError:
            sys.exit(f"spaCy model missing. Run: python -m spacy download {config.SPACY_MODEL}")
    return nlp


def normalise(text):
    """Lowercase, one space between words, no quotes, no possessive 's, no leading "the"."""
    text = " ".join(text.lower().replace("’", "'").split()).strip(" '\".,")
    text = re.sub(r"'s$", "", text)
    text = re.sub(r"^the ", "", text)
    return text.strip(" '\".,")


def terms_in(doc, speaker_names=(), exclude_speakers=None):
    """Return (entities, concepts) of one parsed memory. speaker_names must be lowercase."""
    if exclude_speakers is None:
        exclude_speakers = config.EXCLUDE_SPEAKER_NAMES
    labels = set(config.ENTITY_LABELS) | ({"NORP"} if config.INCLUDE_NORP else set())

    entities = set()
    for ent in doc.ents:
        name = normalise(ent.text)
        if ent.label_ not in labels or not name or name in config.CALENDAR_WORDS:
            continue
        if exclude_speakers and name in speaker_names:
            continue
        entities.add(name)

    concepts = set()
    for token in doc:
        if token.pos_ != "NOUN" or token.ent_type_:  # ent_type_ is set inside every entity span, kept or dropped
            continue
        lemma = token.lemma_.lower()
        if sum(c.isalpha() for c in lemma) < 2:
            continue
        if lemma in config.CONCEPT_STOPLIST or lemma in config.CALENDAR_WORDS or lemma in speaker_names:
            continue
        concepts.add(lemma)
    return entities, concepts


def extract(speaker, exclude_speakers=None):
    """Parse every memory of one speaker. Returns one (entities, concepts) pair per memory."""
    if exclude_speakers is None:
        exclude_speakers = config.EXCLUDE_SPEAKER_NAMES
    key = (speaker["conv"], speaker["speaker"], exclude_speakers)
    if key not in parsed:
        names = {speaker["speaker"].lower(), speaker["other"].lower()}
        docs = load_model().pipe([f["text"] for f in speaker["facts"]], batch_size=32)
        parsed[key] = [terms_in(doc, names, exclude_speakers) for doc in docs]
    return parsed[key]


def kept_terms(extracted, concept_max_percent=config.CONCEPT_MAX_PERCENT, max_group_size=config.MAX_GROUP_SIZE):
    """Return {(kind, term): number of memories with it} for the terms that are allowed to make links."""
    n = len(extracted)
    entity_count = Counter(e for entities, _ in extracted for e in entities)
    concept_count = Counter(c for _, concepts in extracted for c in concepts)

    kept = {}
    for term, count in entity_count.items():
        if 2 <= count <= config.ENTITY_MAX_PERCENT / 100 * n:
            kept[("entity", term)] = count
    for term, count in concept_count.items():
        if config.CONCEPT_MIN_COUNT <= count <= concept_max_percent / 100 * n:
            kept[("concept", term)] = count
    if max_group_size is not None:
        kept = {key: count for key, count in kept.items() if count <= max_group_size}
    return kept


def term_links(extracted, sim=None, similar_min=config.TERM_SIMILAR_MIN, **settings):
    """Return {(a, b): {"terms", "kind", "weight"}} for the pairs of memories linked by a kept term.

    a < b are positions in the speaker's list of memories. kind is entity, concept or both.
    sim is the matrix of topic similarities. With it, a pair that shares only one concept is
    linked only if its similarity is at least similar_min. Without it, every shared term links.
    weight is the sum of log(N / number of memories with the term) over the shared terms,
    so a rare shared term counts for more than a common one.
    """
    n = len(extracted)
    kept = kept_terms(extracted, **settings)

    members = {}  # (kind, term) -> the memories that have it
    for i, (entities, concepts) in enumerate(extracted):
        for kind, found in (("entity", entities), ("concept", concepts)):
            for term in found:
                if (kind, term) in kept:
                    members.setdefault((kind, term), []).append(i)

    shared = {}  # (a, b) -> the kept terms both have
    for key in sorted(members):
        for a, b in combinations(members[key], 2):
            shared.setdefault((a, b), []).append(key)

    links = {}
    for pair in sorted(shared):
        keys = shared[pair]
        kinds = {kind for kind, _ in keys}
        one_concept = len(keys) == 1 and kinds == {"concept"}
        if one_concept and sim is not None and similar_min is not None and sim[pair] < similar_min:
            continue
        links[pair] = {
            "terms": [term for _, term in keys],
            "kind": "both" if len(kinds) == 2 else kinds.pop(),
            "weight": round(sum(math.log(n / kept[key]) for key in keys), 3),
        }
    return links
