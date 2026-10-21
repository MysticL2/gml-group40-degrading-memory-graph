# What is built so far

This file explains, in plain words, what the code does right now and where each part lives. How the graph was designed and why is in [README.md](README.md) and [DECISIONS.md](DECISIONS.md). The full project plan is in [CLAUDE.md](CLAUDE.md).

Last updated: 21 October 2026.

---

## The big picture

The project has five stations. The first two are built.

```
 [1] Healthy memory map  →  [2] Damage simulator  →  [3] Model inputs  →  [4] Models  →  [5] Scores
      BUILT                     BUILT (version 0)        not built           not built      not built
```

1. **Healthy memory map.** Turn one person's conversations into a network: memories are dots, links connect related memories.
2. **Damage simulator.** Pretend the person has dementia. Damage the map and write down, for every memory, whether it is *accessible*, *hard to reach* or *lost*. This is the hidden answer key.
3. **Model inputs.** What a carer could know: the healthy map, plus a few answers to questions.
4. **Models.** Simple baselines first, then graph models (GCN, R-GCN).
5. **Scores.** Compare the model's guesses with the answer key.

We work on **one person: Calvin** (conversation 50 in LoCoMo, 136 memories).

### Who sees what

| The model sees | The model never sees |
|---|---|
| The healthy map (memories and links) | The damaged map |
| What each memory says, its type, when it was said | Which memories are erased or weak |
| Which memories are retellings of the same story | Which links broke |
| Answer counts for 1 in 5 memories (for example "2 out of 5") | The true label of any memory |

Both maps are used, in different jobs. The **healthy** map is the model's input. The **damaged** map is the answer key it learns from and is graded on. If the model saw the damaged map, it could read the answer off it ("no links left, so lost") without learning anything.

---

## Station 1: the healthy memory map (built by the team)

| Step | What happens | File |
|---|---|---|
| Get the data | Download LoCoMo into `data/` | [download_data.py](download_data.py) |
| Cut into memories | Each short fact about Calvin becomes one memory, with its session number (1 to 30) | [src/load_locomo.py](src/load_locomo.py) |
| Draw links | Link two memories if they were said close together (**conversation**), share a name or thing (**term**), or mean something similar (**topic**) | [src/build_graph.py](src/build_graph.py), [src/terms.py](src/terms.py) |
| Settings | Every number the link rules use | [src/config.py](src/config.py) |
| Memory types | Each memory is verbal, emotional, sensory or musical (labelled once by an LLM, saved, never redone) | [src/label_types.py](src/label_types.py), saved in `outputs/labels_qwen3/` |
| Important memories | Memories retold often, or big life events | [analysis/](analysis/), saved in `outputs/important_memories/` |
| One call for everything | `load_graph("Calvin")` gives the whole map | [src/load_graph.py](src/load_graph.py) |

**Calvin's map, checked on 19 October 2026:**
- 136 memories from 30 sessions (March to November 2023)
- 540 links: 73 conversation, 352 term, 245 topic (a link can have more than one type)
- About 8 links per memory
- One big connected group of 134 memories, plus 2 memories with no links
- 62 memories have a question in the dataset that points to them

---

## Station 1b: retold stories (new)

**File:** [src/retold.py](src/retold.py)

**The problem.** Calvin tells some stories more than once. The Frank Ocean tour shows up in sessions 7, 14, 15, 24 and 25. These are not five memories. They are one memory told five times.

**What the code does.** It finds memories that are retellings of each other. It reuses the team's existing rule from [analysis/repeated_memories.py](analysis/repeated_memories.py): very similar meaning (0.7 or more) and said in different sessions. Every memory then gets two extra pieces of information:
- `group`: which story it belongs to (empty if it is told once)
- `mentions`: in how many sessions the story is told (1 if told once)

**Calvin:** 28 memories in 9 retold stories. The biggest has 6 tellings.

**Why the model may see this.** A carer knows which stories a person keeps repeating. It is part of the healthy map, not the hidden damage.

---

## Station 2: the damage simulator (new)

**File:** [src/simulate.py](src/simulate.py)
**Tests:** [tests/test_simulate.py](tests/test_simulate.py)

### What it is

A function, `simulate(graph, seed)`, that takes **any** healthy memory map and returns one damaged version of it. It only needs each memory to have a session number. The `seed` is a number that controls the randomness: the same seed always gives the exact same damage. Different seeds give different damage.

So one healthy map plus 50 seeds gives **50 simulated patients**, each damaged a bit differently.

### What one run does, step by step

**Step 0: retold stories count as one memory.** All tellings of a story share one fate: if one is damaged, they all are. The story is as old as its **first** telling.

**Step 1: pick where the damage starts.** The newest third of memories (the latest sessions) are the starting points, called *seeds*. A retold story counts as old if its first telling was early.

**Step 2: hit the seeds.** Each seed memory is **erased** (gone) with a 70% chance, or else **weak** (still stored, but faded).

**Step 3: spread one step.** Each memory linked to a seed becomes **weak** with a 50% chance. One roll per memory, no matter how many seeds it touches.

**Step 4: break links.**
- A link to an erased memory always breaks.
- A link to a weak memory breaks with a 70% chance.
- A link between two healthy memories always stays.

**Step 5: give each memory its label.**
- Healthy → **accessible**
- Erased → **lost**
- Weak → **hard to reach** if you can still walk along unbroken links from it to some healthy memory (any number of steps). If no such path exists, it is **lost** too (cut off: no cue can reach it).

**Step 6: ask questions, like a carer would.** Every memory is "asked" 5 times. The chance of an answer each time depends on its label:

| Label | Chance of answering each time |
|---|---|
| accessible | 90% |
| hard to reach | 40% |
| lost | 5% |

Then 1 in 5 memories are picked at random to be **revealed**. Only for those does the model see the count (for example "2 out of 5"). The rest look unknown.

### A tiny example

Five memories in a line, A – B – C – D – E, where E is the newest.

1. Say only E is a seed. It turns out **weak** (not erased).
2. Damage spreads to D: D becomes **weak**.
3. The link D–E breaks. The link C–D survives.
4. Labels:
   - A, B, C are **accessible**.
   - D is **hard to reach**: one step to C, which is healthy.
   - E is **lost**: its only link broke, so nothing reaches it. It is "cut off".

### What comes out of one run

| Name | What it holds |
|---|---|
| `y` | The label of every memory: 0 accessible, 1 hard to reach, 2 lost |
| `state` | strong, weak or erased |
| `cause` | Why: `seed`, `spread`, `cut_off` or `none` (kept for the explainability part later) |
| `hops` | For hard-to-reach memories: how many steps to the nearest healthy memory |
| `edge_y` | Every link: 1 still works, 0 broken |
| `answers` | Correct answers out of 5, for every memory |
| `revealed` | Which memories' answers the model may see |

### The settings

All in one place, `DEFAULTS` at the top of [src/simulate.py](src/simulate.py):

| Setting | Value | Meaning |
|---|---|---|
| `seeds_by` | `"age"` | Start the damage at the newest memories (`"random"` for the control test) |
| `seed_frac` | 1/3 | Share of memories that are seeds |
| `p_erase` | 0.7 | Chance a seed is erased instead of weak |
| `p_spread` | 0.5 | Chance damage spreads to a linked memory |
| `p_break` | 0.7 | Chance a link to a weak memory breaks |
| `tries` | 5 | Questions per memory |
| `p_answer` | 0.9 / 0.4 / 0.05 | Answer chance for accessible / hard / lost |
| `reveal_frac` | 0.2 | Share of memories whose answers the model sees |

**Why 0.7 / 0.5 / 0.7.** With 0.5 everywhere, *hard to reach* came out bigger than *lost*. The plan says it should be the smallest group, because in Alzheimer's, hints help less than you would hope. These values fix that and keep as many hard-to-reach memories far from healthy ones as possible. That "far away" part is what a graph model is needed for. The full comparison table is in [CLAUDE.md](CLAUDE.md), section 6.1.

### What it gives on Calvin (50 runs)

| | Accessible | Hard to reach | Lost |
|---|---|---|---|
| Damage starts at newest memories (normal) | 44% | 27% | 29% |
| Damage starts at random memories (control) | 38% | 30% | 32% |

- Every run has at least 26 hard-to-reach memories.
- About 8 weak memories per run are cut off and become lost.
- Steps from a hard-to-reach memory to the nearest healthy one: 1 step 82%, 2 steps 16%, 3 or more 2%.

### How the four research rules are used

The midterm slides promised four rules. Version 0 uses some of them on purpose: we start simple and add one rule at a time, checking each time whether results change.

| Rule (slide 8) | In version 0? | How |
|---|---|---|
| 1. **Newest first** (Ribot's law) | **Yes** | Damage starts at the newest third of memories |
| 2. **Some memories resist** (told often, music, strong feelings) | **Not yet** | `mentions` and memory types are ready, but not used to make memories tougher. Next to add. The only part already in: retold stories are as old as their first telling, so they are safer. |
| 3. **Spreads along links** (Raj et al.) | **Partly** | Damage spreads one step only. Spreading further, step by step, is a planned upgrade. |
| 4. **Cues set the label** (Grober & Buschke; Tulving & Pearlstone) | **Yes** | Hard to reach = weak, but a chain of working links still leads to a healthy memory |

### How to run it

```bash
conda activate gml
python src/simulate.py            # label mix for Calvin over 50 runs
python src/simulate.py --random   # the same, with random damage (the control)
```

In your own code:

```python
from load_graph import load_graph
from retold import add_retold
from simulate import simulate

g = add_retold(load_graph("Calvin"))
run = simulate(g, seed=0)
run["y"]          # labels
run["edge_y"]     # which links still work
```

**Tip:** if your internet is off or slow, start with `HF_HUB_OFFLINE=1`. Otherwise the text model keeps trying to check for updates online and takes minutes.

---

## Seeing it: the memory map explorer (new)

**File:** [src/explore.py](src/explore.py)

A small web page for looking at the map and the simulator. It's built on **Dash Cytoscape**: Cytoscape.js, a common network-drawing library, inside a Python web page. Zooming, dragging and clicking come with the library. Our file only connects it to the map and the simulator.

```bash
conda activate gml
python src/explore.py          # wait about half a minute, then open http://127.0.0.1:8050
```

What you can do:
- **Zoom and move:** scroll to zoom, drag the background to move, drag a memory to move it.
- **Three views:**
  - *Healthy map*: what the model gets. Colour by session, memory type or retold story.
  - *After damage*: the hidden answer key. Teal = accessible, orange = hard to reach, grey = lost; faint dashed lines = broken links.
  - *What the carer sees*: only the asked memories are coloured, red to green by their answer count ("2/5"); the rest are blank.
- **Click a memory:** its text, type, story and links appear on the right, and its neighbours light up. In the damage view you also see its label, why it got that label, and its answer count. For a hard-to-reach memory, the **hint chain** to the nearest healthy memory is drawn as thick teal links.
- **Click a link:** its types, weights and shared terms; in the damage view, whether it broke.
- **Find a memory** by typing a word.
- **Run the simulator:** change the patient (seed), "Next patient →", newest vs. random damage, and the three chances. The map and the counts update at once.

The page shows the hidden answer key on purpose. It is a tool for us, never a model input.

---

## Training and testing: split by patient

**File:** `split_seeds` in [src/simulate.py](src/simulate.py)

We split by **simulated patient**, not by memory:
- `split_seeds(50)` → patients 0–29 for training, 30–39 for checking during training, 40–49 for testing.
- The model is tested on patients it has never seen. Every memory of a test patient is a test example.

**Why.** Splitting the memories of one patient would leave about 27 test memories, with only 5 to 7 hard to reach. One wrong guess would move the score by 15 points. This way is also closer to real life: you would never know the true state of any memory of a real patient. The model learns from simulated patients and is used on a new one.

**Allowed overlap.** All patients share Calvin's healthy map. That is fine, because the healthy map is something you would have in real life. Damage, answers and labels are new for every patient.

---

## Tests

```bash
python -m unittest discover tests
```

32 tests, all passing:
- [tests/test_terms.py](tests/test_terms.py) (by the team): the term-link rules.
- [tests/test_simulate.py](tests/test_simulate.py) (new): each simulator rule on small hand-made maps.
  - The same seed gives the same run.
  - Seeds are the newest third.
  - Erased memories are lost and their links break.
  - A weak memory with a path to a healthy one is hard to reach; without one it is lost.
  - Damage spreads one step only.
  - The hint chain walks to the nearest accessible memory.
  - Retold stories share one fate and use the age of their first telling.
  - Answer counts follow the label.
  - Train and test patients never overlap.

---

## Known limits right now

- **Age means "when it was talked about", not "when it happened".** All memories come from 8 months of chats. A memory about Calvin's childhood that he mentions in session 29 counts as new, so the simulator may damage it early. That is backwards. Only a few memories are like this (about 2–3 for Calvin). How to handle them is still an open question.
- **Random damage doesn't match the normal label mix yet** (38/30/32 vs 44/27/29). It needs its own settings before the two can be compared.
- **Most hard-to-reach memories are one step from a healthy one (82%).** If a simple "count the links" method does as well as the graph model, we turn on longer spreading.
- **The term links are not rated by hand yet.** If the ratings come back bad, the map changes, and the numbers above will too.

## Not built yet

| Next | What | File (planned) |
|---|---|---|
| 1 | Save the healthy map as two tables and share them, so everyone has the exact same map | `src/adapter.py` |
| 2 | Turn the tables into the format PyTorch Geometric needs | `src/load.py` |
| 3 | Build what the model sees, with checks that nothing hidden leaks in | `src/features.py` |
| 4 | Simple baselines: most common label, count links, features only, label propagation | `src/baselines.py` |
| 5 | Graph models: GCN, R-GCN, link scorer | `src/models.py` |
| 6 | Run everything and save scores | `src/run.py`, `results/` |
