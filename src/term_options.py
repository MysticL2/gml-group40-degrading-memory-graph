"""Compare ways to make the term links fewer and stronger, for one speaker. Nothing here changes the graph.

Run from the main folder:
    python src/term_options.py                 (Caroline)
    python src/term_options.py Calvin
Writes outputs/term_report/options_<conv>_<speaker>.md

"Any shared term" links two memories as soon as they share one kept term. The rules below start from it:
  1  keep each memory's TOP_LINKS strongest term links (ties broken by topic similarity)
  2  concepts may appear in at most X_LOW % of the memories
  3  share 2 or more terms, or a named entity
  4  drop "generic" concepts: nouns that at least GENERIC_MIN_SPEAKERS of the 20 speakers use
  5  as 3, but one shared concept is also enough when the two memories are similar in meaning.
     This is the rule the graph uses (config.TERM_SIMILAR_MIN).
"""
import os
import random
import re
import sys
from collections import Counter

sys.path.insert(0, os.path.dirname(__file__))
import config
from build_graph import build, similarity
from load_locomo import find_person, load
from terms import extract, term_links

TOP_LINKS = 3
X_LOW = 5
GENERIC_MIN_SPEAKERS = 10
THRESHOLDS = [0.3, 0.4, 0.5, 0.6]  # values of TERM_SIMILAR_MIN shown in the "why" table
SAMPLE = 15
PHOTO_EXAMPLE = ("conv-48", "Deborah", 67, 129)  # the weak link a reviewer pointed at

OPTIONS = ["any", "1", "2", "3", "4", "5"]
NAMES = {
    "any": "Any shared term",
    "1": f"1: top {TOP_LINKS} per memory",
    "2": f"2: X = {X_LOW}%",
    "3": "3: 2+ terms, or a name",
    "4": "4: no generic words",
    "5": f"5: rule 3, or one word and similarity {config.TERM_SIMILAR_MIN}+ (in the graph)",
}

other_links = {}  # (conversation, speaker) -> (topic pairs, conversation pairs), as positions


def generic_words(speakers):
    """Concepts that many speakers use in 2 or more memories, such as "life" or "friend"."""
    used_by = Counter()
    for sp in speakers:
        counts = Counter(c for _, concepts in extract(sp) for c in concepts)
        used_by.update(c for c, n in counts.items() if n >= 2)
    return {c for c, n in used_by.items() if n >= GENERIC_MIN_SPEAKERS}


def cosines(speaker):
    """Topic similarity between every pair of memories, with the same text cleaning as build()."""
    names = f"{speaker['speaker']}|{speaker['other']}".lower()
    return similarity([re.sub(names, " ", f["text"].lower()).strip() for f in speaker["facts"]])


def topic_and_conversation(speaker):
    """The pairs of memories with a topic link and with a conversation link. No rule here changes them."""
    key = (speaker["conv"], speaker["speaker"])
    if key not in other_links:
        g = build(speaker)
        index = {f["id"]: i for i, f in enumerate(speaker["facts"])}
        pairs = {t: {tuple(sorted((index[a], index[b]))) for a, b, d in g.edges(data=True) if t in d["types"]}
                 for t in ("topic", "conversation")}
        other_links[key] = (pairs["topic"], pairs["conversation"])
    return other_links[key]


def top_per_memory(links, sim):
    """Keep a link if it is among the TOP_LINKS strongest links of either of its two memories."""
    by_memory = {}
    for (a, b), link in links.items():
        by_memory.setdefault(a, []).append((-link["weight"], -sim[a, b], b, (a, b)))
        by_memory.setdefault(b, []).append((-link["weight"], -sim[a, b], a, (a, b)))
    keep = {pair for ranked in by_memory.values() for *_, pair in sorted(ranked)[:TOP_LINKS]}
    return {pair: links[pair] for pair in sorted(keep)}


def options(speaker, generic):
    """Return {option: term links} for one speaker."""
    extracted = extract(speaker)
    sim = cosines(speaker)
    any_term = term_links(extracted)
    no_generic = [(entities, concepts - generic) for entities, concepts in extracted]
    return {
        "any": any_term,
        "1": top_per_memory(any_term, sim),
        "2": term_links(extracted, concept_max_percent=X_LOW),
        "3": {p: l for p, l in any_term.items() if len(l["terms"]) >= 2 or l["kind"] != "concept"},
        "4": term_links(no_generic),
        "5": term_links(extracted, sim),
    }


def measure(speaker, links):
    """Counts for one speaker and one set of term links, with the conversation and topic links added."""
    topic, conversation = topic_and_conversation(speaker)
    other = topic | conversation
    n = len(speaker["facts"])
    kinds = Counter(l["kind"] for l in links.values())
    linked = {i for pair in links for i in pair}
    degree = Counter(i for pair in other | set(links) for i in pair)
    return {"n": n, "term": len(links), "entity": kinds["entity"] + kinds["both"], "concept": kinds["concept"],
            "also_topic": len(set(links) & topic), "new": len(set(links) - other),
            "all": len(other | set(links)), "no_term": n - len(linked), "max_degree": max(degree.values())}


def table(header, rows):
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    return "\n".join(lines + ["| " + " | ".join(str(c) for c in row) + " |" for row in rows])


def counts_table(stats):
    """stats: {option: list of measure() results, one per speaker}."""
    rows = []
    for o in OPTIONS:
        s = stats[o]
        n = sum(x["n"] for x in s)
        total = lambda key: sum(x[key] for x in s)
        rows.append([NAMES[o], total("term"), total("entity"), total("concept"), total("new"), total("all"),
                     f"{2 * total('all') / n:.1f}", f"{total('no_term')} ({100 * total('no_term') / n:.0f}%)",
                     max(x["max_degree"] for x in s)])
    return table(["rule", "term links", "with a name", "words only", "new pairs", "all links in the graph",
                  "links per memory", "memories with no term link", "most links on one memory"], rows)


def why_table(speakers):
    """What each value of TERM_SIMILAR_MIN would give, over all speakers."""
    rows = []
    for t in THRESHOLDS:
        term = also_topic = new_one_word = 0
        for sp in speakers:
            topic, conversation = topic_and_conversation(sp)
            links = term_links(extract(sp), cosines(sp), similar_min=t)
            term += len(links)
            also_topic += len(set(links) & topic)
            new_one_word += sum(1 for p, l in links.items()
                                if len(l["terms"]) == 1 and l["kind"] == "concept" and p not in topic | conversation)
        chosen = " (chosen)" if t == config.TERM_SIMILAR_MIN else ""
        rows.append([f"{t}{chosen}", term, f"{also_topic} ({100 * also_topic / term:.0f}%)", new_one_word])
    return table(["similarity at least", "term links", "also a topic link", "new pairs through one shared word"], rows)


def mark(pair, by_option):
    return ["yes" if pair in by_option[o] else "-" for o in OPTIONS[1:]]


if __name__ == "__main__":
    name = sys.argv[1] if len(sys.argv) > 1 else "Caroline"
    conv = sys.argv[2] if len(sys.argv) > 2 else None
    person = find_person(name, conv)
    speakers = load()
    generic = generic_words(speakers)

    mine = options(person, generic)
    everyone = {o: [] for o in OPTIONS}
    for sp in speakers:
        for o, links in options(sp, generic).items():
            everyone[o].append(measure(sp, links))
    one = {o: [measure(person, mine[o])] for o in OPTIONS}

    texts = [f["text"] for f in person["facts"]]
    sim = cosines(person)
    rng = random.Random(config.SEED)
    sample = sorted(rng.sample(sorted(mine["any"]), min(SAMPLE, len(mine["any"]))))
    sample_rows = [[texts[a], texts[b], "; ".join(mine["any"][(a, b)]["terms"]), f"{sim[a, b]:.2f}"] + mark((a, b), mine)
                   for a, b in sample]

    p_conv, p_name, a, b = PHOTO_EXAMPLE
    photo_person = next(sp for sp in speakers if (sp["conv"], sp["speaker"]) == (p_conv, p_name))
    photo = options(photo_person, generic)
    photo_row = [photo_person["facts"][a]["text"], photo_person["facts"][b]["text"],
                 "; ".join(photo["any"][(a, b)]["terms"]), f"{cosines(photo_person)[a, b]:.2f}"] + mark((a, b), photo)
    header = ["memory A", "memory B", "shared terms", "topic similarity"] + [f"kept by {o}" for o in OPTIONS[1:]]

    report = f"""# Rules for fewer, stronger term links: {person['speaker']} ({person['conv']})

Made by `python src/term_options.py {person['speaker']}`. Numbers only. Nothing here changes the graph.

"Any shared term" links two memories as soon as they share one kept term (`src/config.py`: X = {config.CONCEPT_MAX_PERCENT}%, cap {config.MAX_GROUP_SIZE}). It made the graph too dense, and many links through one ordinary word were weak. Each rule below starts from it.

- **1**: each memory keeps its {TOP_LINKS} strongest term links. A link stays if it is in the top {TOP_LINKS} of either memory. Equal weights are ordered by topic similarity.
- **2**: a concept may appear in at most {X_LOW}% of the memories.
- **3**: the two memories share 2 or more terms, or a named entity.
- **4**: drop the {len(generic)} nouns that at least {GENERIC_MIN_SPEAKERS} of the 20 speakers use in 2 or more memories: {', '.join(sorted(generic))}.
- **5**: rule 3, and one shared concept is also enough when the topic similarity of the two memories is at least {config.TERM_SIMILAR_MIN}. **This is the rule the graph uses.**

"With a name" counts links of kind entity or both. "New pairs" are term links between two memories that have no topic link and no conversation link. "All links in the graph" adds the conversation and topic links, which no rule changes.

## {person['speaker']}

{counts_table(one)}

## All 20 speakers

{counts_table(everyone)}

## Why rule 5, and why {config.TERM_SIMILAR_MIN}

- Rules 1 and 2 both keep links through rare words: rule 1 because a rare word gives a higher weight, rule 2 because it removes the frequent words. A person's main themes are their frequent words, so both drop those links (see "pride", "art" and "adoption" in the sample below) and keep weak ones. Rule 2 also leaves more memories without a term link.
- Rule 3 is the cleanest and uses no similarity, but it leaves most memories without a term link.
- Rule 4 removes few links, and not the weak ones through words such as "photo".
- Rule 5 keeps the links of rule 3 and adds one-word links only between memories that are also related in meaning.

The value has to stay below the topic threshold ({config.TOPIC_MIN}). At {config.TOPIC_MIN} and above, most kept links are pairs that already have a topic link, so the rule adds few new pairs. All 20 speakers:

{why_table(speakers)}

In Caroline's sample of 15 links, the one-word links that look right ("pride", "adoption", the art show) score 0.43 or more, and the ones that look weak ("home", "kid", "friend") score 0.31 or less. 0.4 sits between them. That was judged by eye on 15 links, not tuned, and some links above 0.4 are still loose ("life", "peace"). The ratings in `review_links.csv` are the way to check it.

Limit: with rule 5 the term links partly depend on the same similarity as the topic links, so the two link types are not fully independent.

## The same {len(sample)} links under each rule

{len(sample)} random "any shared term" links of {person['speaker']} (seed {config.SEED}).

{table(header, sample_rows)}

## The photo example

The link a reviewer found weak ({p_name}, {p_conv}).

{table(header, [photo_row])}
"""
    os.makedirs(os.path.join("outputs", "term_report"), exist_ok=True)
    path = os.path.join("outputs", "term_report", f"options_{person['conv']}_{person['speaker']}.md")
    with open(path, "w", encoding="utf-8") as f:
        f.write(report)
    print("Saved", path)
