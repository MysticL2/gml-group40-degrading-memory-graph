# What is built so far

This file explains, in plain words, what the code does right now and where each part lives. How the graph was designed and why is in [README.md](README.md) and [DECISIONS.md](DECISIONS.md).

Last updated: 23 October 2026 (the two simulator branches merged into one).

---

## The big picture

The project has five stations. The first two are built.

```
 [1] Healthy memory map  →  [2] Damage simulator  →  [3] Model inputs  →  [4] Models  →  [5] Scores
      BUILT                     BUILT (merged)           not built           not built      not built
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
| Which memories belong to one important episode, and in how many sessions it is told | Which links broke |
| Recall tries for 1 in 5 memories, only ones with a dataset question (for example "3 of 5 came back, 1 only with a cue") | The true label of any memory or link |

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

## Station 1b: important memories on the map

**File:** `add_importance` in [src/simulator.py](src/simulator.py)

**The problem.** Calvin tells some stories more than once. The Frank Ocean tour shows up in sessions 7, 14, 15, 24 and 25. These are not five memories. They are one memory told five times. Other memories are big life events (a car accident, a new house).

**What the code does.** It reads the **hand-reviewed** important episodes (`outputs/important_memories/<conv>_<person>_episodes.json`, made by [analysis/important_episodes.py](analysis/important_episodes.py)) and gives every memory:

| Attribute | Meaning |
|---|---|
| `episode` | Which important episode it belongs to, or empty when it is not important |
| `role` | `central` (the main telling) or `retelling` |
| `retold` | True when its episode is told in 3 or more sessions |
| `mentions` | In how many sessions its episode is told (1 when it is not important) |
| `significance` | The highest qwen3 score (1 to 5) in its episode when the episode is significant, otherwise 1 |

All tellings of one episode get the same values. **Calvin:** 29 important memories in 14 episodes. 4 episodes are retold (19 memories); the Frank Ocean tour has 7 memories over 5 sessions.

**Why the model may see this.** A carer knows which stories a person keeps repeating and which events mattered to them. It is part of the healthy map, not the hidden damage.

**Earlier version.** Branch 1's `src/retold.py` found retold stories automatically (9 stories). It is replaced by the hand-reviewed episodes, which the team checked and agreed on. Its ideas live on: shared fate, age of the first telling, and `mentions`.

---

## Station 2: the damage simulator

**File:** [src/simulator.py](src/simulator.py)
**Tests:** [tests/test_simulator.py](tests/test_simulator.py)

This is the merge of two branches: Branch 2's `Simulator` (graded damage, toughness, weighted spreading, calibration) is the base. Branch 1's ideas were added to it (shared fate, labels by chains of working links, link labels, the split by patient, the explorer and its tests).

### How to use it

```python
from load_graph import load_graph
from simulator import SEVERITY, Simulator, add_importance, split_seeds

g = add_importance(load_graph("Calvin"))
sim = Simulator(g)                      # or Simulator(g, leak=0.6) to change a setting
run = sim.run("medium", seed=0)         # one simulated patient

run.labels        # task 1: accessible, hard or lost, per memory
run.link_labels   # task 2: working or broken, per link (smaller id, larger id)
run.observed      # the memories the carer asked about
run.tries         # their 5 recall tries: free_recall, cued_recall or no_recall
```

The same seed always gives the exact same patient. One healthy map plus 50 seeds gives 50 simulated patients.

### What one run does, step by step

**Rule 1: newest first** (Ribot's law). Every memory starts with some damage. Memories from the first session start low (`recency_floor`, 0.1), memories from the last session start at 1, with random noise in between, so patients differ.

**Shared fate.** All tellings of one important episode are **one memory**: they are as old as the **first** telling, share one damage value, and are cued by the best link of any telling. So they always get the same label.

**Rule 2: tough memories resist.** Retold memories (`t_retold`, 0.3) and significant ones (`t_significance`, up to 0.1) keep less of the damage that reaches them. Musical and emotional toughness exist but are off, since the sources disagree (reasons in the code).

**Rule 3: damage spreads along links** (Raj et al.). Over 5 rounds, each memory takes on part (`leak`, 0.3) of the damage of its neighbours, weighted by link strength. A strong link to a damaged memory passes on more damage than a weak one.

**Rule 4: cues set the label** (Tulving & Pearlstone; Grober & Buschke).
- **accessible:** little damage, comes back without a cue
- **hard to reach:** not erased, and a **chain of working links** leads to an accessible memory. The cue is the first step of that chain
- **lost:** erased (too much damage), or no chain reaches anything the person can still recall

A link works while its strength (its weight × how intact both memories are) is at least 0.2 and neither memory is erased. Otherwise it is **broken**: that is the task 2 label.

**Recall tries: what the model sees.** For 1 in 5 memories, chosen only among those with a dataset question (62 for Calvin), the carer asks 5 times. Each try comes back without a cue, with the cue, or not at all, with a bit of noise. Cued recall works only if every link of the chain works.

### Link strength

Each link gets one weight from its types. Each type is a chance that one memory brings up the other:
- conversation: 0.9
- topic: its similarity (0.5 to 0.9)
- term: by **rank** among all term links, from 0.5 to 0.9. By rank, so one very high term weight does not push all the others down to 0.5

The weight is the chance that **at least one** type brings it up: 1 − (1 − chance₁) × (1 − chance₂) × …. Every type is capped at 0.9 (`max_cue`), so no single type makes a link certain, and links with more types are stronger.

### Severity and calibration

| Severity | Target: accessible / hard / lost |
|---|---|
| mild | 70 / 20 / 10% |
| medium | 50 / 30 / 20% |
| severe | 30 / 30 / 40% |

The overall damage level and the erase threshold are not set by hand. For each severity they are picked **once**, so the labels hit the target **on average** over 20 calibration runs (with their own seeds, from 1,000,000 on). Every run of that severity then uses them, so each patient varies around the target, as real patients do. (`calibrate_each_run=True` makes every run hit the target exactly instead, but then a model could learn "exactly 10% are lost".)

### The settings and why

| Setting | Value | Why |
|---|---|---|
| `recency_floor` | 0.1 | At 0.1, old normal memories are lost **less** than newer important ones, which matches the literature. At 0.5 the order breaks. See `analysis/compare_settings.py` |
| `seed_noise` | 0.5 | Two runs agree on about 70% of labels; at 0.2 runs were too alike |
| `t_retold` | 0.3 | Rehearsed memories hold up better (Müller et al.). Lower values change little |
| `t_significance` | 0.1 | Weak, since emotion helps memory in some studies and hurts it in others (De Vita et al.) |
| `t_max` | 0.9 | No memory is immune |
| `max_cue` | 0.9 | No single link type is certain. Our own choice |
| `rounds`, `leak` | 5, 0.3 | How far and how strongly damage spreads. See the note on leak below |
| `free_recall_threshold`, `cue_threshold` | 0.6, 0.2 | Strength needed to come back alone, and for a link to work |
| `observed`, `tries`, `try_noise` | 0.2, 5, 0.05 | Midterm plan: 1 in 5 memories, 5 tries. At 0.05 accessible memories come back freely in about 83% of tries |
| `shuffle_damage` | False | True for the random control: same amount of damage, on random memories |

**A note on leak.** Branch 2 found that the GCN only beat the baselines at `leak` 0.6. That makes sense: when damage does not spread along links, neighbours tell the model nothing. But we do **not** pick leak because our model wins, since that is the "easy by construction" problem from the midterm feedback. Leak 0.6 still keeps the literature order (see below), but only just at severe (old normal 18% vs newer important 21% lost). So **0.3 stays the default, and model results are reported at both 0.3 and 0.6.**

### What it gives on Calvin (20 runs per severity)

| | mild | medium | severe |
|---|---|---|---|
| accessible / hard / lost | 70 / 19 / 11% | 51 / 29 / 20% | 30 / 31 / 40% |
| lowest to highest accessible over the runs | 63–77% | 45–57% | 23–37% |
| broken links | 15% | 30% | 57% |
| lost: erased / no chain | 14.1 / 0.9 | 24.8 / 2.0 | 41.8 / 12.3 |
| damage, oldest vs newest third of sessions | 0.24 / 0.40 | 0.30 / 0.49 | 0.40 / 0.65 |
| damage, retold vs other memories | 0.17 / 0.35 | 0.21 / 0.44 | 0.28 / 0.58 |
| hard memories: mean chain length / chains longer than 1 link | 1.03 / 0.7 | 1.07 / 2.8 | 1.20 / 7.3 |
| retold stories with mixed labels | 0 of 4 | 0 of 4 | 0 of 4 |

The severities do not overlap. The healthy mean link strength is 0.73.

**Literature order** (share lost, severe, current settings; age = first telling):

| old important | old normal | newer important | newer normal |
|---|---|---|---|
| 0% | 9% | 26% | 61% |

Age matters most, and importance helps within each age group. This holds at every severity for every setting we tried with `recency_floor` up to 0.3, and for `leak` 0.6. Only 6 memories are newer and important, so that column is noisy.

### How to check it

```bash
python analysis/damage_stats.py       # the table above
python analysis/compare_settings.py   # the literature order for several settings
python analysis/damage_pictures.py    # pictures of the graph after each severity
```

**Tip:** if your internet is off or slow, start with `HF_HUB_OFFLINE=1`. Otherwise the text model keeps trying to check for updates online and takes minutes.

---

## Seeing it: the memory map explorer

**File:** [src/explore.py](src/explore.py)

A small web page for looking at the map and the simulator. It's built on **Dash Cytoscape**: Cytoscape.js, a common network-drawing library, inside a Python web page.

```bash
python src/explore.py          # wait about half a minute, then open http://127.0.0.1:8050
python src/explore.py Melanie  # another person (no important memories, so no extra toughness)
```

What you can do:
- **Zoom and move:** scroll to zoom, drag the background to move, drag a memory to move it.
- **Three views:**
  - *Healthy map*: what the model gets. Colour by session, memory type or important episode.
  - *After damage*: the hidden answer key. Teal = accessible, orange = hard to reach, grey = lost; faint dashed lines = broken links.
  - *What the carer sees*: only the asked memories are coloured, red to green by how many of the 5 tries came back; the rest are blank.
- **Click a memory:** its text, type, episode and links. In the damage view also its label, why it got that label, its damage and toughness, and its tries. For a hard-to-reach memory, the **hint chain** to a memory they can recall is drawn as thick teal links.
- **Click a link:** its types, weights, shared terms and combined weight; in the damage view, whether it broke and its strength.
- **Find a memory** by typing a word.
- **Run the simulator:** change the patient (seed), "Next patient →", the severity, and realistic vs. random damage. The first run of a severity takes a few seconds (calibration).

The page shows the hidden answer key on purpose. It is a tool for us, never a model input.

---

## Training and testing: split by patient

**File:** `split_seeds` in [src/simulator.py](src/simulator.py)

We split by **simulated patient**, not by memory:
- `split_seeds(50)` → patients 0–29 for training, 30–39 for checking during training, 40–49 for testing.
- Run every patient at every severity. The same seed at mild, medium and severe is the **same patient at a later stage**, so all of a patient's runs stay in one split.

```python
split = split_seeds(50)
train = [sim.run(severity, seed) for seed in split["train"] for severity in SEVERITY]
```

**Why.** Splitting the memories of one patient would leave about 27 test memories, with only 5 to 7 hard to reach. One wrong guess would move the score by 15 points. This way is also closer to real life: you would never know the true state of any memory of a real patient. The model learns from simulated patients and is used on a new one.

**Allowed overlap.** All patients share Calvin's healthy map. That is fine, because the healthy map is something you would have in real life. Damage, tries and labels are new for every patient.

---

## Tests

```bash
python -m unittest discover tests
```

- [tests/test_terms.py](tests/test_terms.py) (by the team): the term-link rules.
- [tests/test_simulator.py](tests/test_simulator.py): each simulator rule on small hand-made maps.
  - Newer memories get more damage; retold memories get less; damage leaks only to linked memories.
  - Hard to reach needs a chain of working links to an accessible memory; an erased memory breaks the chain.
  - Tellings of a story share age, damage and label (and do not when `shared_fate=False`).
  - Term weights are spread by rank; no single link type reaches 1.
  - Labels hit the severity targets on average, runs vary, and `calibrate_each_run` hits them exactly.
  - The same seed gives the same run; another seed gives another run.
  - Every link has a working or broken label that matches the broken links.
  - The random control moves the damage; only memories with a question get tries; tries follow the label.
  - Train, val and test patients never overlap; calibration seeds are never used for patients.

---

## Known limits right now

- **Age means "when it was talked about", not "when it happened".** All memories come from 8 months of chats. A memory about Calvin's childhood that he mentions in session 29 counts as new, so the simulator may damage it early. That is backwards. Only a few memories are like this (about 2–3 for Calvin). How to handle them is still an open question.
- **Important memories are almost never lost** (0–5% when old). That fits the literature for old important memories, but makes them easy to guess.
- **Only 6 newer important memories**, so the "newer important" numbers are noisy.
- **Most hard-to-reach memories are one link from an accessible one** (mean chain length 1.03–1.20). If a simple "count the links" method does as well as the graph model, that is why.
- **Only Calvin has reviewed important memories.** For other people, no memory gets extra toughness.
- **The term links are not rated by hand yet.** If the ratings come back bad, the map changes, and the numbers above will too.

## Not built yet

| Next | What | File (planned) |
|---|---|---|
| 1 | Save the healthy map as two tables and share them, so everyone has the exact same map | `src/adapter.py` |
| 2 | Turn the tables into the format PyTorch Geometric needs | `src/load.py` |
| 3 | Build what the model sees, with checks that nothing hidden leaks in | `src/features.py` |
| 4 | Simple baselines: most common label, count links, features only, label propagation, KNN | `src/baselines.py` |
| 5 | Graph models: GCN, R-GCN, GAT / graph transformer, link scorer | `src/models.py` |
| 6 | Run everything at leak 0.3 and 0.6, and save scores | `src/run.py`, `results/` |