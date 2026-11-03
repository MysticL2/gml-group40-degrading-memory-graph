"""Numbers about the term links, for all 20 speakers.

Run from the main folder:
    python analysis/term_report.py
Writes outputs/term_report/report.md. It also makes review_links.csv, the links to rate by hand,
but only if that file does not exist yet, so ratings are never overwritten.
The report only gives numbers. What we decided from them is in docs/DECISIONS.md.
"""
import csv
import os
import random
import statistics
import sys
from collections import Counter

import numpy as np
import spacy

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import config
from build_graph import build, cosines
from load_locomo import load
from terms import extract, kept_terms, load_model, term_links

OUT = os.path.join("outputs", "term_report")
KINDS = ["entity", "concept", "both"]
EXAMPLES = [("conv-26", "Caroline"), ("conv-43", "Tim"), ("conv-50", "Calvin")]  # speakers shown in section 4
X_VALUES = [5, 10, 25]
SAMPLE_PER_KIND = 30
RATING_SCALE = """- **2**: really relevant. The two memories are about the same event, person, place or activity.
- **1**: a bit relevant. They share a feeling or theme, but are about different events.
- **0**: not relevant. They only share a word."""


def table(header, rows):
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return "\n".join(lines)


def pct(part, whole):
    return f"{100 * part / whole:.0f}%" if whole else "-"


def nodes_of(pairs):
    return {i for pair in pairs for i in pair}


def study(speaker):
    """Everything the report needs about one speaker, read from the graph that build() makes."""
    g = build(speaker)
    n = g.number_of_nodes()
    term = {(a, b): d for a, b, d in g.edges(data=True) if "term" in d["types"]}
    conversation = [(a, b) for a, b, d in g.edges(data=True) if "conversation" in d["types"]]
    by_kind = {k: [pair for pair, d in term.items() if d["term_kind"] == k] for k in KINDS}
    via_entity = nodes_of(by_kind["entity"] + by_kind["both"])
    via_concept = nodes_of(by_kind["concept"] + by_kind["both"])

    # best cosine of each memory (the stored topic weights are rounded, so 0.4996 would look like 0.5)
    sim = cosines(speaker)
    np.fill_diagonal(sim, 0)
    weak = {f["id"] for f, score in zip(speaker["facts"], sim.max(axis=1)) if score < config.TOPIC_MIN}  # only forced topic links
    in_conversation = nodes_of(conversation)

    overlap = {}
    for k in KINDS:
        topic = sum(1 for pair in by_kind[k] if "topic" in term[pair]["types"])
        conv = sum(1 for pair in by_kind[k] if "conversation" in term[pair]["types"])
        alone = sum(1 for pair in by_kind[k] if len(term[pair]["types"]) == 1)
        overlap[k] = (len(by_kind[k]), topic, conv, alone)

    with_partner = term_links(extract(speaker, exclude_speakers=False), sim)
    return {
        "speaker": speaker, "graph": g, "n": n, "term": term, "by_kind": by_kind,
        "via_entity": len(via_entity), "via_concept": len(via_concept), "via_any": len(via_entity | via_concept),
        "overlap": overlap, "weak": len(weak), "sim": sim,
        "forced_only": {
            "conversation only": len(weak - in_conversation),
            "+ entity-kind term links": len(weak - in_conversation - via_entity),
            "+ concept-kind term links": len(weak - in_conversation - via_concept),
            "+ all term links": len(weak - in_conversation - via_entity - via_concept),
        },
        "partner_links": len(set(with_partner) - set(term)),
    }


def name(speaker):
    return f"{speaker['conv']} {speaker['speaker']}"


def section_1(studies):
    rows = []
    for s in studies:
        k = {kind: len(s["by_kind"][kind]) for kind in KINDS}
        rows.append([name(s["speaker"]), s["n"], len(s["term"]), k["entity"], k["concept"], k["both"],
                     pct(s["via_entity"], s["n"]), pct(s["via_concept"], s["n"]), pct(s["via_any"], s["n"])])
    n = sum(s["n"] for s in studies)
    total = ["**all 20**", n, sum(len(s["term"]) for s in studies)]
    total += [sum(len(s["by_kind"][kind]) for s in studies) for kind in KINDS]
    total += [pct(sum(s[key] for s in studies), n) for key in ("via_entity", "via_concept", "via_any")]
    header = ["speaker", "memories", "term links", "kind: entity", "kind: concept", "kind: both",
              "memories linked through an entity", "memories linked through a concept", "memories with any term link"]
    return table(header, rows + [total])


def section_2(studies):
    rows = []
    for k in KINDS + ["all"]:
        kinds = KINDS if k == "all" else [k]
        links, topic, conv, alone = (sum(s["overlap"][kind][i] for s in studies for kind in kinds) for i in range(4))
        rows.append([k, links, f"{topic} ({pct(topic, links)})", f"{conv} ({pct(conv, links)})", f"{alone} ({pct(alone, links)})"])
    return table(["kind", "term links", "also a topic link", "also a conversation link", "term link only"], rows)


def section_3(studies):
    keys = list(studies[0]["forced_only"])
    rows = [[name(s["speaker"]), s["n"], s["weak"]] + [s["forced_only"][key] for key in keys] for s in studies]
    rows.append(["**all 20**", sum(s["n"] for s in studies), sum(s["weak"] for s in studies)]
                + [sum(s["forced_only"][key] for s in studies) for key in keys])
    return table(["speaker", "memories", "best cosine below " + str(config.TOPIC_MIN)] + keys, rows)


def section_4(studies):
    """Top kept terms for three speakers."""
    out = []
    for s in studies:
        sp = s["speaker"]
        if (sp["conv"], sp["speaker"]) not in EXAMPLES:
            continue
        kept = kept_terms(extract(sp))
        out.append(f"**{name(sp)}** ({s['n']} memories)\n")
        for kind in ("entity", "concept"):
            top = sorted(((t, c) for (k, t), c in kept.items() if k == kind), key=lambda x: (-x[1], x[0]))[:20]
            listed = ", ".join(f"{t} ({c})" for t, c in top) if top else "none"
            out.append(f"- Kept {kind} terms, most frequent first (number of memories): {listed}")
        every = Counter(t for found in extract(sp) for group in found for t in group)
        dropped = sorted(((t, c) for t, c in every.items() if c >= 2 and ("entity", t) not in kept and ("concept", t) not in kept),
                         key=lambda x: (-x[1], x[0]))[:15]
        out.append("- Dropped as too common: " + (", ".join(f"{t} ({c})" for t, c in dropped) or "none") + "\n")
    return "\n".join(out)


def section_5(studies):
    rows = []
    for x in X_VALUES:
        for cap in (config.MAX_GROUP_SIZE, None):
            degrees, kinds, largest = [], Counter(), {"entity": (0, ""), "concept": (0, "")}
            for s in studies:
                extracted = extract(s["speaker"])
                links = term_links(extracted, s["sim"], concept_max_percent=x, max_group_size=cap)
                degree = Counter(i for pair in links for i in pair)
                degrees += [degree[i] for i in range(len(extracted))]
                kinds.update(link["kind"] for link in links.values())
                for (kind, term), count in kept_terms(extracted, concept_max_percent=x, max_group_size=cap).items():
                    largest[kind] = max(largest[kind], (count, f"{term}, {s['speaker']['speaker']}"))
            degrees.sort()
            share = lambda low, high: pct(sum(1 for d in degrees if low <= d <= high), len(degrees))
            rows.append([x, "on" if cap else "off", sum(kinds.values()), kinds["entity"], kinds["concept"], kinds["both"],
                         f"{statistics.mean(degrees):.1f}", int(statistics.median(degrees)),
                         degrees[int(0.9 * len(degrees))], degrees[-1],
                         share(0, 0), share(1, 5), share(6, 20), share(21, 10 ** 9),
                         f"{largest['entity'][0]} ({largest['entity'][1]})", f"{largest['concept'][0]} ({largest['concept'][1]})"])
    header = ["X (%)", f"cap {config.MAX_GROUP_SIZE}", "term links", "kind: entity", "kind: concept", "kind: both",
              "degree mean", "median", "90th pct", "max", "degree 0", "1-5", "6-20", "21+",
              "largest entity group", "largest concept group"]
    return table(header, rows)


def write_sample(studies, path):
    """Write the links to rate by hand, unless the file is already there. Returns the number of links per kind."""
    if os.path.exists(path):  # never overwrite ratings; delete the file to draw a new sample
        with open(path, newline="", encoding="utf-8") as f:
            return Counter(row["kind"] for row in csv.DictReader(f))
    rng = random.Random(config.SEED)
    rows = []
    for kind in KINDS:
        pool = [(s, pair) for s in studies for pair in sorted(s["by_kind"][kind])]
        for s, (a, b) in rng.sample(pool, min(SAMPLE_PER_KIND, len(pool))):
            g = s["graph"]
            rows.append([kind, s["speaker"]["conv"], s["speaker"]["speaker"], a, b, g.nodes[a]["text"], g.nodes[b]["text"],
                         "; ".join(g[a][b]["terms"]), "", ""])
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["kind", "conv", "speaker", "memory_a", "memory_b", "text_a", "text_b", "shared_terms",
                         "rating_1", "rating_2"])  # 0, 1 or 2: see RATING_SCALE
        writer.writerows(rows)
    return Counter(row[0] for row in rows)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    studies = [study(sp) for sp in load()]
    print("Built", len(studies), "graphs")

    sampled = write_sample(studies, os.path.join(OUT, "review_links.csv"))

    partner = sum(s["partner_links"] for s in studies)
    partner_who = ", ".join(f"{s['speaker']['speaker']} {s['partner_links']}" for s in studies if s["partner_links"])
    cap = config.MAX_GROUP_SIZE
    report = f"""# Term links report

Made by `python analysis/term_report.py`. Numbers only: what we decided from them is in `docs/DECISIONS.md`.

Settings (all in `src/config.py`): spaCy {spacy.__version__} with `{config.SPACY_MODEL}` {load_model().meta['version']};
entity labels {', '.join(config.ENTITY_LABELS)}; NORP {'on' if config.INCLUDE_NORP else 'off'};
entity limit {config.ENTITY_MAX_PERCENT}% of a speaker's memories; concept in at least {config.CONCEPT_MIN_COUNT} memories and at most X = {config.CONCEPT_MAX_PERCENT}%;
max_group_size {cap}; a link through one shared concept needs a topic similarity of at least {config.TERM_SIMILAR_MIN}; seed {config.SEED}. Sections 1 to 4, 6 and 7 use these settings. Section 5 varies X and the cap.

A term link has a kind: **entity** (the two memories share only named entities), **concept** (only nouns) or **both**.

## 1. Links per speaker

"Linked through an entity" counts memories with at least one link of kind entity or both. "Through a concept" counts kind concept or both.

{section_1(studies)}

## 2. Overlap with the other link types

Share of term links whose pair of memories also has a topic link or a conversation link. Topic links include the forced "most similar" ones.

{section_2(studies)}

## 3. Memories that rely only on the forced "most similar" link

A memory with a best cosine below {config.TOPIC_MIN} gets a topic link only because of the forced rule.
The columns count how many of those memories have no other link, depending on which other links are counted.
"Conversation only" is the starting point. Each "+" column adds one set of links to the conversation links.

{section_3(studies)}

## 4. Most frequent kept terms

{section_4(studies)}

## 5. Degree distribution and largest group

Term links only, all 2,541 memories pooled. X is the concept limit. It does not affect entities, whose limit stays at {config.ENTITY_MAX_PERCENT}%.
"Degree" is the number of term links of a memory. The four share columns give the share of memories in each degree range.
"Largest group" is the largest number of memories of one speaker that share one kept term.

{section_5(studies)}

## 6. Links for manual review

`review_links.csv` has {sum(sampled.values())} random term links from all speakers: {', '.join(f'{sampled[k]} of kind {k}' for k in KINDS)}. It is made once (seed {config.SEED}) and then left alone, so ratings are kept. Delete it to draw a new sample.
Columns: both memory texts, the shared terms and the kind, plus `rating_1` and `rating_2`, one for each of two reviewers.
Each reviewer rates every link without looking at the other's ratings:

{RATING_SCALE}

## 7. The speakers' own names

The two speakers' names are not entities (`EXCLUDE_SPEAKER_NAMES = True`). With the setting off, the partner's name would add {partner} links in total ({partner_who or 'none'}), and none for the other speakers, whose partner's name is over the {config.ENTITY_MAX_PERCENT}% limit or the cap.
"""
    with open(os.path.join(OUT, "report.md"), "w", encoding="utf-8") as f:
        f.write(report)
    print("Saved", os.path.join(OUT, "report.md"))
