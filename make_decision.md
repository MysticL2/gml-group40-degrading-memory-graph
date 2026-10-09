# Decisions to make about the term links

> **Update.** Decisions 1 and 2 below led to a stricter rule, which is now in the graph: two memories that share only one concept are linked only if their topic similarity is at least 0.4. A shared named entity, or 2 or more shared terms, is still enough on its own. This brings the term links from 7,438 to 4,648 (Caroline: 412 to 270, and 10.4 to 7.7 links per memory overall). The reasoning and the other rules we tried are in `outputs/term_report/options_conv-26_Caroline.md`. The numbers in the rest of this file describe the earlier rule. Decisions 3 to 5 are still open, and the review in decision 1 is still needed to check the 0.4. The two pictures of Caroline (decision 6) have been redrawn.

The old entity rule (matching capitalised words) has been replaced by "term" links: two memories are linked when they share a named entity or a concept (a noun). The code works and is tested, but six choices are still open and need the team.

All numbers are for the 20 speakers together unless stated, and come from `outputs/term_report/report.md`. Settings are in `src/config.py`.

## What the change did

| | Old entity rule | New term links |
|---|---|---|
| Links | 656 | 7,438 |
| Weekday, month or nationality words used as names | 21 different ones ("Friday" 28 times) | 0 |
| Memories whose only link is the forced "most similar" topic link | 122 | 42 |

- Term links by kind: 343 entity, 7,030 concept, 65 both.
- 86% of memories have at least one term link: 85% through a concept, 8% through an entity.
- Term is now the largest link type, ahead of topic (4,309). Caroline went from 229 links to 531, about 10 per memory.

## 1. Do term links add enough beyond topic links?

- 74% of term links connect a pair that has no topic link and no conversation link. 24% also have a topic link, 6% a conversation link.
- So they are mostly new pairs. Nobody has checked yet whether those pairs are real associations.
- **To do:** two people rate `outputs/term_report/review_links.csv`. It has 90 random links (30 per kind) with both memory texts, the shared terms, and two empty columns for the ratings.

## 2. How dense should the graph be?

The concept limit X (a concept may appear in at most X% of a person's memories) sets the density.

| X | Term links, cap on | Term links, cap off | Memories with no term link (cap on) |
|---|---|---|---|
| 5% | 4,074 | 4,246 | 23% |
| 10% (current) | 7,438 | 8,289 | 14% |
| 25% | 7,780 | 13,799 | 13% |

- The question is whether about 10 links per memory suits the damage simulator, or whether X should drop to 5.
- With the cap on, raising X above 10 changes little, because 12 memories is already about 10% of a typical speaker.

## 3. Should the group cap apply to entities?

- Any term found in more than 12 of a person's memories is skipped. This applies to entities and concepts alike.
- It removes the largest real entities: "Harry Potter" for Tim and "Boston" for Calvin, both in 14 memories.
- These are the hub-like memories, so this choice affects the hub experiment (E2).
- Without the cap, links involving an entity rise from 408 to 589.

## 4. Should the conversation partner's name count as an entity?

- Currently both speakers' own names are excluded, as in the old rule (`EXCLUDE_SPEAKER_NAMES = True`).
- Allowing the partner's name would add 170 links, but only for four speakers: Caroline 5, Melanie 48, Jon 58, Jolene 59.
- For the other sixteen the partner's name is over the 25% limit or the cap, so it would add nothing. The effect would be uneven across people.

## 5. Which nouns belong on the stoplist?

- 95% of term links come from concepts, and many concepts are abstract nouns: "journey", "experience", "importance", "difference", "impact".
- The concepts that create the most links are "friend", "nature", "work", "life", "support", "trip" and "family".
- The stoplist has the general words from the brief, plus "other" and time words such as "weekend" and "morning". Abstract nouns are still allowed.
- The review in decision 1 will show whether concept links through abstract nouns are meaningful.

## 6. Regenerate the committed pictures of Caroline?

- `outputs/conv-26_Caroline.png` and `outputs/conv-26_Caroline_labels.png` were made before the term links and were left untouched.
- `python src/one_person.py` redraws both. The new version with term links is already saved separately as `outputs/term_report/conv-26_Caroline_terms.png`.

## Also worth knowing

- **Few entities for some people.** Five speakers have at most one link involving an entity, so for them "term" means "concept".
- **Fewer entity links than before.** Links involving an entity fell from 656 to 408. The old count was inflated by false matches, and the cap removes the two largest groups.
- **Model size.** `requirements.txt` now installs the spaCy model `en_core_web_trf`, a 460 MB download. Everyone must use the same model, or the graphs differ.
- **Smaller choices** made where the brief was open are listed at the end of `outputs/term_report/report.md`.
