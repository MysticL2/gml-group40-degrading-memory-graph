# LoCoMo Dataset Summary (`locomo10.json`)

## Overview

The file contains **10 long-term conversations**, each between two unique speakers. Each conversation is split into multiple **sessions** (chat sessions spread over days/weeks), and comes with extracted **facts (observations)**, **event summaries**, **session summaries**, and a **QA set** for evaluation.

Each top-level entry (one per conversation) has these fields:

| Field | Description |
|---|---|
| `sample_id` | Conversation ID (e.g. `conv-26`) |
| `conversation` | Speaker names + session dialogue turns, keyed by `session_N` and `session_N_date_time` |
| `observation` | Per-session list of extracted **facts** about each speaker, each fact tagged with the dialogue turn ID (`dia_id`) it was derived from |
| `event_summary` | Per-session short list of key events per speaker, plus a `date` |
| `session_summary` | Per-session natural-language paragraph summarizing that session |
| `qa` | Question/answer pairs with `evidence` (dia_id references) and a `category` label |

A dialogue turn looks like:
```json
{"speaker": "Caroline", "dia_id": "D1:1", "text": "Hey Mel! Good to see you! How have you been?"}
```

A fact (observation) looks like:
```json
["Caroline attended an LGBTQ support group recently and found the transgender stories inspiring.", "D1:3"]
```
— i.e. `[fact_text, source_dia_id]`.

## Dataset-level totals

| Metric | Total | Avg per conversation |
|---|---|---|
| Conversations | 10 | — |
| Dialogue turns (utterances) | 5,882 | 588.2 |
| Sessions | 272 | 27.2 |
| Facts (observations) | 2,541 | 254.1 |
| QA pairs | 1,986 | 198.6 |

## Per-conversation breakdown

| Conversation | Speaker A | Speaker B | Sessions | Turns | Facts (A) | Facts (B) | Facts (total) | QA pairs |
|---|---|---|---|---|---|---|---|---|
| conv-26 | Caroline | Melanie | 19 | 419 | 102 | 82  | 184 | 199 |
| conv-30 | Jon      | Gina    | 19 | 369 | 86  | 83  | 169 | 105 |
| conv-41 | John     | Maria   | 32 | 663 | 172 | 152 | 324 | 193 |
| conv-42 | Joanna   | Nate    | 29 | 629 | 146 | 120 | 266 | 260 |
| conv-43 | Tim      | John    | 29 | 680 | 126 | 141 | 267 | 242 |
| conv-44 | Audrey   | Andrew  | 28 | 675 | 152 | 125 | 277 | 158 |
| conv-47 | James    | John    | 31 | 689 | 134 | 134 | 268 | 190 |
| conv-48 | Deborah  | Jolene  | 30 | 681 | 142 | 149 | 291 | 239 |
| conv-49 | Evan     | Sam     | 25 | 509 | 124 | 116 | 240 | 196 |
| conv-50 | Calvin   | Dave    | 30 | 568 | 136 | 119 | 255 | 204 |

Facts are fairly balanced between the two speakers in each conversation (each speaker contributes roughly half).

## QA category distribution

| Category | Count | Likely meaning (per LoCoMo paper) |
|---|---|---|
| 1 | 282 | Single-hop |
| 2 | 321 | Temporal reasoning |
| 3 | 96  | Multi-hop |
| 4 | 841 | Open-domain knowledge |
| 5 | 446 | Adversarial |

*(Category labels are inferred from the original LoCoMo paper's taxonomy — worth double-checking against the paper/repo if category semantics matter for your task.)*

## Notes for graph construction

A natural graph structure per conversation could look like:
- **Nodes**: dialogue turns, facts, speakers, sessions, and/or QA items.
- **Edges**: 
  - turn → turn (sequential dialogue order)
  - fact → turn (`dia_id` provenance link)
  - fact → speaker (ownership)
  - QA → fact/turn (`evidence` links)
  - session → turn (containment)
- Facts naturally decay/compound over time across sessions — this seems well-suited to a "memory degradation" framing (e.g. edge weights that decay with session distance, or facts becoming contradicted/superseded later in the conversation).

Once you share the exact project task, we can decide on the right node/edge schema and labeling for the GNN.
