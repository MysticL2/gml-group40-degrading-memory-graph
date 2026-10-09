# Term links report

Made by `python src/term_report.py`. Numbers only: nothing here is a decision.

Settings (all in `src/config.py`): spaCy 3.8.16 with `en_core_web_trf` 3.8.0;
entity labels PERSON, GPE, LOC, FAC, ORG, EVENT, WORK_OF_ART, PRODUCT; NORP off;
entity limit 25% of a speaker's memories; concept in at least 2 memories and at most X = 10%;
max_group_size 12; seed 0. Sections 1 to 4, 6 and 7 use these settings. Section 5 varies X and the cap.

A term link has a kind: **entity** (the two memories share only named entities), **concept** (only nouns) or **both**.

## 1. Links per speaker

"Old entity links" is the capitalised-word rule that the term links replace. It is no longer in the graph.
"Linked through an entity" counts memories with at least one link of kind entity or both. "Through a concept" counts kind concept or both.

| speaker | memories | old entity links | term links | kind: entity | kind: concept | kind: both | memories linked through an entity | memories linked through a concept | memories with any term link |
|---|---|---|---|---|---|---|---|---|---|
| conv-26 Caroline | 102 | 3 | 412 | 0 | 411 | 1 | 2% | 90% | 90% |
| conv-26 Melanie | 82 | 0 | 136 | 0 | 136 | 0 | 0% | 71% | 71% |
| conv-30 Jon | 86 | 0 | 172 | 0 | 172 | 0 | 0% | 77% | 77% |
| conv-30 Gina | 83 | 1 | 143 | 0 | 142 | 1 | 2% | 71% | 71% |
| conv-41 John | 172 | 15 | 558 | 6 | 548 | 4 | 3% | 91% | 91% |
| conv-41 Maria | 152 | 5 | 495 | 1 | 491 | 3 | 3% | 90% | 90% |
| conv-42 Joanna | 146 | 4 | 483 | 0 | 482 | 1 | 1% | 89% | 89% |
| conv-42 Nate | 120 | 4 | 363 | 3 | 360 | 0 | 5% | 73% | 76% |
| conv-43 Tim | 126 | 114 | 267 | 13 | 249 | 5 | 14% | 80% | 83% |
| conv-43 John | 141 | 4 | 396 | 6 | 388 | 2 | 9% | 89% | 91% |
| conv-44 Audrey | 152 | 29 | 476 | 25 | 450 | 1 | 9% | 86% | 88% |
| conv-44 Andrew | 125 | 77 | 467 | 70 | 392 | 5 | 14% | 83% | 86% |
| conv-47 James | 134 | 32 | 246 | 22 | 218 | 6 | 16% | 80% | 85% |
| conv-47 John | 134 | 5 | 420 | 2 | 415 | 3 | 7% | 87% | 87% |
| conv-48 Deborah | 142 | 23 | 641 | 14 | 625 | 2 | 6% | 93% | 93% |
| conv-48 Jolene | 149 | 14 | 354 | 4 | 347 | 3 | 4% | 82% | 83% |
| conv-49 Evan | 124 | 12 | 383 | 7 | 372 | 4 | 9% | 90% | 91% |
| conv-49 Sam | 116 | 3 | 229 | 2 | 226 | 1 | 3% | 83% | 83% |
| conv-50 Calvin | 136 | 264 | 490 | 126 | 345 | 19 | 22% | 85% | 88% |
| conv-50 Dave | 119 | 47 | 307 | 42 | 261 | 4 | 17% | 88% | 89% |
| **all 20** | 2541 | 656 | 7438 | 343 | 7030 | 65 | 8% | 85% | 86% |

## 2. Overlap with the other link types

Share of term links whose pair of memories also has a topic link or a conversation link. Topic links include the forced "most similar" ones.

| kind | term links | also a topic link | also a conversation link | term link only |
|---|---|---|---|---|
| entity | 343 | 120 (35%) | 31 (9%) | 211 (62%) |
| concept | 7030 | 1629 (23%) | 370 (5%) | 5249 (75%) |
| both | 65 | 52 (80%) | 17 (26%) | 11 (17%) |
| all | 7438 | 1801 (24%) | 418 (6%) | 5471 (74%) |

## 3. Memories that rely only on the forced "most similar" link

A memory with a best cosine below 0.5 gets a topic link only because of the forced rule.
The columns count how many of those memories have no other link, depending on which other links are counted.
"Conversation only" is the starting point. Each "+" column adds one set of links to the conversation links.

| speaker | memories | best cosine below 0.5 | conversation only | + old entity links | + entity-kind term links | + concept-kind term links | + all term links |
|---|---|---|---|---|---|---|---|
| conv-26 Caroline | 102 | 14 | 3 | 3 | 3 | 1 | 1 |
| conv-26 Melanie | 82 | 11 | 3 | 3 | 3 | 2 | 2 |
| conv-30 Jon | 86 | 5 | 0 | 0 | 0 | 0 | 0 |
| conv-30 Gina | 83 | 8 | 2 | 2 | 2 | 1 | 1 |
| conv-41 John | 172 | 22 | 6 | 6 | 6 | 3 | 3 |
| conv-41 Maria | 152 | 21 | 10 | 10 | 10 | 2 | 2 |
| conv-42 Joanna | 146 | 21 | 9 | 8 | 9 | 2 | 2 |
| conv-42 Nate | 120 | 18 | 6 | 6 | 6 | 2 | 2 |
| conv-43 Tim | 126 | 24 | 5 | 4 | 5 | 2 | 2 |
| conv-43 John | 141 | 32 | 15 | 15 | 15 | 3 | 3 |
| conv-44 Audrey | 152 | 10 | 4 | 4 | 4 | 2 | 2 |
| conv-44 Andrew | 125 | 10 | 6 | 6 | 6 | 3 | 3 |
| conv-47 James | 134 | 31 | 17 | 17 | 17 | 6 | 6 |
| conv-47 John | 134 | 30 | 14 | 14 | 14 | 6 | 6 |
| conv-48 Deborah | 142 | 17 | 4 | 4 | 4 | 1 | 1 |
| conv-48 Jolene | 149 | 10 | 4 | 3 | 4 | 1 | 1 |
| conv-49 Evan | 124 | 15 | 2 | 2 | 2 | 0 | 0 |
| conv-49 Sam | 116 | 15 | 7 | 7 | 7 | 4 | 4 |
| conv-50 Calvin | 136 | 15 | 4 | 3 | 4 | 1 | 1 |
| conv-50 Dave | 119 | 9 | 5 | 5 | 5 | 0 | 0 |
| **all 20** | 2541 | 338 | 126 | 122 | 126 | 42 | 42 |

## 4. Most frequent kept terms

**conv-26 Caroline** (102 memories)

- Kept entity terms, most frequent first (number of memories): becoming nicole (2)
- Kept concept terms, most frequent first (number of memories): art (10), journey (10), adoption (9), friend (9), kid (8), self (8), counseling (7), group (7), pride (7), experience (6), health (6), center (5), lgbtq+ (5), painting (5), parade (5), story (5), strength (5), youth (5), agency (4), event (4)
- Dropped as too common: love (14), support (13), acceptance (12), community (12), family (11)

**conv-43 Tim** (126 memories)

- Kept entity terms, most frequent first (number of memories): lebron (4), j.k. rowling (3), patrick rothfuss (3), uk (3), galway (2), game of thrones (2), name of the wind (2)
- Kept concept terms, most frequent first (number of memories): novel (9), world (7), fan (6), trip (6), game (5), interest (5), movie (5), team (5), travel (5), basketball (4), experience (4), picture (4), reality (4), story (4), writing (4), adventure (3), article (3), break (3), challenge (3), collection (3)
- Dropped as too common: book (23), fantasy (22), harry potter (14)

**conv-50 Calvin** (136 memories)

- Kept entity terms, most frequent first (number of memories): tokyo (11), frank ocean (10), japan (10), ferrari (2)
- Kept concept terms, most frequent first (number of memories): artist (12), dream (8), tour (8), work (8), crowd (7), friend (7), studio (7), album (6), inspiration (5), support (5), culture (4), dedication (4), energy (4), festival (4), life (4), passion (4), progress (4), trip (4), accident (3), art (3)
- Dropped as too common: music (38), car (21), boston (14)

Weekday, month and nationality check over all 20 speakers. The nationality list is every span spaCy labelled NORP or LANGUAGE in the data: canadian, english, european, german, hawaiian, irish, japanese, mediterranean, midwestern, peruvian, spanish.

- Old rule, such words it used as names (times found): friday (28), japanese (8), german (7), saturday (6), monday (4), sunday (4), tuesday (4), wednesday (4), august (3), peruvian (3), canadian (1), english (1), european (1), hawaiian (1), irish (1), july (1), mediterranean (1), midwestern (1), september (1), spanish (1), thursday (1)
- New rule, such words among the kept terms: none (0)

## 5. Degree distribution and largest group

Term links only, all 2,541 memories pooled. X is the concept limit. It does not affect entities, whose limit stays at 25%.
"Degree" is the number of term links of a memory. The four share columns give the share of memories in each degree range.
"Largest group" is the largest number of memories of one speaker that share one kept term.

| X (%) | cap 12 | term links | kind: entity | kind: concept | kind: both | degree mean | median | 90th pct | max | degree 0 | 1-5 | 6-20 | 21+ | largest entity group | largest concept group |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 5 | on | 4074 | 362 | 3666 | 46 | 3.2 | 2 | 8 | 19 | 23% | 57% | 20% | 0% | 12 (toby, Andrew) | 7 (teammate, John) |
| 5 | off | 4246 | 534 | 3657 | 55 | 3.3 | 2 | 8 | 24 | 22% | 57% | 21% | 0% | 14 (harry potter, Tim) | 7 (teammate, John) |
| 10 | on | 7438 | 343 | 7030 | 65 | 5.9 | 5 | 13 | 31 | 14% | 42% | 43% | 1% | 12 (toby, Andrew) | 12 (tournament, John) |
| 10 | off | 8289 | 514 | 7700 | 75 | 6.5 | 5 | 15 | 36 | 13% | 39% | 45% | 3% | 14 (harry potter, Tim) | 15 (kid, John) |
| 25 | on | 7780 | 343 | 7372 | 65 | 6.1 | 5 | 14 | 31 | 13% | 41% | 44% | 2% | 12 (toby, Andrew) | 12 (tournament, John) |
| 25 | off | 13799 | 501 | 13210 | 88 | 10.9 | 8 | 25 | 48 | 8% | 30% | 44% | 17% | 14 (harry potter, Tim) | 28 (family, John) |

## 6. Links for manual review

`review_links.csv` has 90 random term links from all speakers: 30 of kind entity, 30 of kind concept, 30 of kind both (seed 0).
Columns: both memory texts, the shared terms and the kind, plus two empty columns for two reviewers.

## 7. Caroline's graph

`conv-26_Caroline_terms.png`: Caroline's graph with the term links in purple. A link with several types shows each colour.

## Choices made where the brief was open

- **Speakers' own names are not entities** (`EXCLUDE_SPEAKER_NAMES = True`), as in the old rule. With the setting off, the partner's name would add 173 links in total (Caroline 5, Melanie 51, Jon 58, Jolene 59), and none for the other speakers, whose partner's name is over the 25% limit or the cap.
- **One model for everyone.** `config.SPACY_MODEL` names one model. The code stops with the install command if it is missing; it does not fall back to another model, because that would give teammates different graphs.
- **Masking** is done by skipping every noun inside any entity span, kept or dropped. The text is not parsed a second time.
- **Compound nouns are split**: "support group" gives the concepts "support" and "group".
- **Weekday and month names** are also on a fixed list (`CALENDAR_WORDS`), so they can never become a term even if the model mislabels one.
- **An entity needs at least 2 memories** to be kept, since one memory cannot form a link.
- **The cap applies to entities and concepts alike.**
- **Stoplist**: the words given in the brief plus similar ones (see `CONCEPT_STOPLIST`). Abstract nouns such as "importance" or "experience" are not on it.
