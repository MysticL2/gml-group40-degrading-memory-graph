# Decisions

What we decided about the memory graph and what is still open. How the graph works is in the README. All settings are in `src/config.py`.

The numbers here are for all 20 people unless stated. To get them again, or for more detail, run the scripts in `analysis/`.

## Decided

### No forced topic link
Earlier, every memory was always linked to its most similar memory, even below 0.5.
We dropped this after talking to the lecturer: memories with no links are fine.

### Term links replace the old name matching
- The first rule linked memories that shared a capitalised word. It treated "Friday" and "Japanese" as names and split "Harry Potter" in two.
- Now spaCy finds the names (entities), and nouns outside names are concepts. Both are "terms".
- The model is `en_core_web_trf`, the same for everyone. The code stops if it is missing. It does not fall back to a smaller model, because that would give each of us a different graph.

### Which terms count
- **Entities:** people, places, organisations, events, titles and products. Dates, numbers, languages and nationalities are left out.
- **Concepts:** a noun that appears in at least 2 and at most 10% of a person's memories, and is not on the stoplist of very general words.
- **Cap:** a term found in more than 12 of a person's memories is skipped, so one term cannot link a large group.
- **Limit for concepts stays at 10%.** We tried 5%. It removed a person's main themes (for Caroline: "art", "pride", "adoption") and kept links through rare words.

### When two memories get a term link
A link is made when two memories share:
- a named entity, or
- 2 or more terms, or
- 1 concept, and their topic similarity is at least 0.4.

Why the third case has a condition:
- Without it there were 7,438 term links, and 90% of them shared exactly one word. Many were weak: a photo of a yoga pose was linked to a photo of someone's mother.
- With it there are 4,648 term links. Caroline went from 531 links in total to 391, or 7.7 per memory.

Why 0.4:
- It has to stay below the topic threshold of 0.5. Above that, the rule mostly repeats the topic links.

  | Similarity at least | Term links | Also a topic link | New pairs through one shared word |
  |---|---|---|---|
  | 0.3 | 6,125 | 29% | 3,685 |
  | 0.4 (chosen) | 4,648 | 39% | 2,255 |
  | 0.5 | 3,061 | 56% | 790 |
  | 0.6 | 1,832 | 64% | 122 |

- In a sample of 15 of Caroline's links, the one-word links that looked right scored 0.43 or more and the weak ones 0.31 or less.
- This was judged by eye on 15 links. It is not tuned (see "Rate the term links" below).

Other rules we tried and dropped:

| Rule | Term links | Why not |
|---|---|---|
| Keep each memory's 3 strongest term links | 3,757 | Favours rare words, drops the person's main themes, and removes half of the name links |
| Concepts in at most 5% of memories | 4,074 | Same problem, and 23% of memories have no term link |
| Only names, or 2 or more shared terms | 1,071 | Cleanest, but 69% of memories have no term link |
| Drop 19 words that most people use ("life", "friend") | 5,465 | Removes few links, and not the weak ones |

### A link keeps all its types
A pair of memories linked in more than one way has one link that stores every type. The pictures show each colour.

### Which questions count as recall attempts
Each conversation's questions are used for both speakers. We skip two kinds:
- **Trick questions** (category 5): they ask about the wrong person on purpose, so the answer is not one of the memories. 892 of the 3,972 questions (counted over both speakers).
- **Questions only about the other speaker**: they name the other speaker and not this one. 1,372 of the 3,972.

For Calvin, 73 questions are left, and 62 of his 136 memories have at least one.

### Route labels: qwen3 with a music word check
- The labels are made with `qwen3:8b` instead of `llama3`. The prompt also changed: when more than one label fits, pick musical, then sensory, then emotional, then verbal; a shared photo is sensory only if the memory is about what is in it; and there are more examples of verbal vs. emotional.
- llama3 labelled 34 of Caroline's 102 memories emotional. qwen3 labels 11. The llama3 set is kept in `outputs/labels_llama3/` to compare.
- The LLM often missed music, so a word check ("song", "guitar", "concert", ...) marks a memory musical before the LLM is asked.
- All 20 people are labelled. The labels are fixed: everyone uses the committed files.

### We use Calvin's graph
`analysis/label_spread.py` compares how evenly each person's memories are spread over the 4 route labels (evenness: 1 = all equally common, 0 = all the same label). Calvin scores highest:

| Person | Memories | Verbal | Emotional | Sensory | Musical | Evenness | Rarest label |
|---|---|---|---|---|---|---|---|
| **Calvin** | 136 | 65 | 11 | 8 | 52 | **0.79** | 6% |
| Dave | 119 | 72 | 7 | 15 | 25 | 0.76 | 6% |
| Melanie | 82 | 50 | 6 | 22 | 4 | 0.72 | 5% |
| Deborah | 142 | 86 | 9 | 41 | 6 | 0.70 | 4% |
| Caroline | 102 | 73 | 11 | 14 | 4 | 0.63 | 4% |

Most people have almost no musical memories (7 have 0 or 1), so the musical route could not be tested on them. Calvin is a musician, so music comes up often.

### How we rate links
Two people rate each link in `outputs/term_report/review_links.csv` without looking at each other's ratings:
- **2**: really relevant. Same event, person, place or activity.
- **1**: a bit relevant. A shared feeling or theme, but different events.
- **0**: not relevant. They only share a word.


## Open Questions

### 1. Rate the term links (first thing to do)
- 91% of term links come from concepts, not names. We have not checked whether they are good.
- Two of us rate the 90 links in `outputs/term_report/review_links.csv` (30 per kind).
- **If the concept links turn out bad, we keep only links that share a name.** That leaves 408 term links, and only 8% of memories would have one. Five people would have at most one.
- To agree before rating: what counts as "bad" (for example, the share of 0 ratings among concept links).
- The ratings also check the 0.4.

### 2. Should the cap of 12 apply to names?
It removes the largest real entities: "Harry Potter" for Tim and "Boston" for Calvin, both in 14 memories. These are hub-like memories, so this matters for the hub experiment (E2). Now that we use Calvin, this affects our graph directly.

### 3. Should the conversation partner's name count as an entity?
Now both speakers' names are left out. Allowing the partner's name would add 177 links, but only for four people (Caroline, Melanie, Jon, Jolene).

### 4. Abstract nouns
Words such as "journey", "experience" and "importance" are still concepts. The ratings will show whether to add them to the stoplist.

### 5. Settings are not tuned
The conversation window (3 lines), topic links (top 3, 0.5) and term settings (25%, 10%, 12, 0.4) were picked by looking at results.

### 6. Calvin's labels are uneven too
- Emotional (11) and sensory (8) memories are few, so results for those routes rest on few memories.
- 49 of his 52 musical memories come from the word check, not the LLM. A memory that only mentions a concert in passing still counts as musical.
- The labels are not hand checked. Checking Calvin's 136 would be quick and would cover the graph we use.

### 7. Term and topic links are not independent
A term link through one concept uses the same similarity as the topic links. This weakens any comparison of "do link types matter".
