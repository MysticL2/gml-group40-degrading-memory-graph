# What is built so far

This file explains, in plain words, what the code does right now and where each part lives: the memory map, the damage simulator and the models. How the graph was designed and why is in [README.md](README.md) and [docs/DECISIONS.md](docs/DECISIONS.md). Longer walkthroughs and the model review are in [docs/](docs/).

Last updated: 4 November 2026 (frozen map, realistic carer hint, memory classifier: GCN and GraphSAGE, link scorer and cue ranking, tuning, baselines for both tasks, explainability step 1: the answer key).

---

## The big picture

The project has five stations. All five are built, for both tasks: task 1 (one label per memory) and task 2 (which links still work, and which cue to try).

```
 [1] Healthy memory map  →  [2] Damage simulator  →  [3] Model inputs  →  [4] Models  →  [5] Scores
      BUILT, frozen             BUILT                    BUILT               BUILT           BUILT
                                                                             task 1: GCN, GraphSAGE
                                                                             task 2: link scorer
                                                                             + baselines for both
```

1. **Healthy memory map.** Turn one person's conversations into a network: memories are dots, links connect related memories.
2. **Damage simulator.** Pretend the person has dementia. Damage the map and write down, for every memory, whether it is *accessible*, *hard to reach* or *lost*. This is the hidden answer key.
3. **Model inputs.** What a carer could know: the healthy map, plus a few answers to questions.
4. **Models.** Graph models that guess each memory's label (GCN, GraphSAGE), and a separate one that scores each link (task 2), next to simple baselines for both tasks. An explainability study checks what the task 1 model relies on. R-GCN comes next.
5. **Scores.** Compare the model's guesses with the answer key, on patients the model never saw.

We work on **one person: Calvin** (conversation 50 in LoCoMo, 136 memories).

### Who sees what

| The model sees | The model never sees |
|---|---|
| The healthy map (memories and links, with their types and weights) | The damaged map |
| What each memory says, its type, when it was said | Any memory's damage |
| Whether a memory is part of a much-retold story, and in how many sessions it is told (not which memories tell the same story) | Which links broke |
| Recall tries for 1 in 5 memories, only ones with a dataset question (for example "3 of 5 came back, 1 only with a cue") | The true label of any memory or link |

Both maps are used, in different jobs. The **healthy** map is the model's input. The **damaged** map is the answer key it learns from and is graded on. If the model saw the damaged map, it could read the answer off it ("no links left, so lost") without learning anything.

Short answers to the questions that come up most are in [Common questions](#common-questions).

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
| Freeze it | Save the map once to files and load it back, so everyone uses the exact same map | [src/adapter.py](src/adapter.py), saved in `outputs/frozen/` |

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

## Station 1c: the frozen map

**File:** [src/adapter.py](src/adapter.py)
**Tests:** [tests/test_adapter.py](tests/test_adapter.py)

**The problem.** Building the map runs spaCy and Sentence-BERT, which takes about 30 seconds and can give slightly different results on different machines or library versions. Then two teammates could train on two slightly different maps.

**What the code does.** `python src/adapter.py` builds Calvin's map once (with the important memories) and saves it to `outputs/frozen/conv-50_Calvin/`:
- `nodes.csv`: one row per memory (its text, session, type, episode, mentions, whether it has a question, …);
- `edges.csv`: one row per link, with its types and their weights;
- `embeddings.npy`: the 384 numbers of each memory's text.

`load_frozen("Calvin", "conv-50")` reads them back in under a second, with no spaCy or Sentence-BERT. It gives exactly the same graph as `add_importance(load_graph("Calvin"))`, down to the order of every memory's neighbours, which the simulator depends on. Checked: 90 patients (30 seeds × 3 severities) give identical labels, cues, tries and model inputs on both.

**Freeze again** (and commit the new files) only when the map changes, for example after the term links are rated.

---

## Station 2: the damage simulator

**File:** [src/simulator.py](src/simulator.py)
**Tests:** [tests/test_simulator.py](tests/test_simulator.py)

This is the merge of two branches: Branch 2's `Simulator` (graded damage, toughness, weighted spreading, calibration) is the base. Branch 1's ideas were added to it (shared fate, labels by chains of working links, link labels, the split by patient, the explorer and its tests).

### How to use it

```python
from adapter import load_frozen
from simulator import SEVERITY, Simulator, split_seeds

g = load_frozen("Calvin", "conv-50")    # the frozen map, with the important memories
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

**Recall tries: what the model sees.** For 1 in 5 memories, chosen only among those with a dataset question (62 for Calvin), the carer asks 5 times. Each try comes back without a cue, with the cue, or not at all, with a bit of noise. The cue is the **carer's hint**: the memory with the strongest link on the healthy map (`hint="healthy"`, the default), since a carer cannot see which links still work. As for the labels, a hint only helps when it leads back to something the person can still recall: its link has to work, and the hint has to be accessible, or hard with its own working chain. `hint="best"` uses the hidden best chain instead (the first merged version, which no carer could know). With the carer's hint, a rule on the tries alone is right for 88 / 91 / 84% of the asked memories (mild / medium / severe), against 91 / 94 / 93% with the hidden chain.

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
| `hint` | "healthy" | The carer hints with the strongest healthy link; "best" = the hidden best chain |
| `shuffle_damage` | False | True for the random control: same amount of damage, on random memories |

**A note on leak.** Branch 2 found that the GCN only beat the baselines at `leak` 0.6 (when trained inside one patient on its 27 asked memories; across patients the picture is different, see "Stations 3 to 5"). That makes sense: when damage does not spread along links, neighbours tell the model nothing. But we do **not** pick leak because our model wins, since that is the "easy by construction" problem from the midterm feedback. Leak 0.6 still keeps the literature order (see below), but only just at severe (old normal 18% vs newer important 21% lost). So **0.3 stays the default, and model results are reported at both 0.3 and 0.6.**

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

## Stations 3 to 5: the memory classifier (task 1)

**Files:** [src/gcn_data.py](src/gcn_data.py) (model inputs), [src/gcn_model.py](src/gcn_model.py) (the models), [src/gcn_train.py](src/gcn_train.py) (training), [src/gcn_metrics.py](src/gcn_metrics.py) (scores), [src/run_gcn.py](src/run_gcn.py) (the whole experiment)
**Tests:** `tests/test_gcn_*.py`, [tests/test_run_gcn.py](tests/test_run_gcn.py)

**The task.** For a new simulated patient, guess every memory's label (accessible, hard to reach or lost) from the healthy map and the recall tries of the 27 asked memories. The real test is the **109 memories nobody asked about**: for the asked ones the tries nearly give the answer away.

### What one patient looks like to the model

`run_to_data` in `gcn_data.py` turns one simulator run into one small graph:

| Part | Size (Calvin) | What it holds |
|---|---|---|
| Memory table `x` | 136 × 395 | one row per memory, below |
| Links | 1,080 | the 540 healthy links, each in both directions. Link types and weights are not used yet |
| Answer `y` | 136 | the hidden label, used only to learn from (training patients) and to grade (test patients) |

The 395 numbers of each memory:

| Numbers | What | The same for every patient? |
|---|---|---|
| 384 | the meaning of its text (Sentence-BERT) | yes |
| 4 | its type: verbal, emotional, sensory, musical | yes |
| 1 | its age: session ÷ 30 | yes |
| 1 | mentions: in how many sessions its story is told, scaled to 0–1 | yes |
| 1 | retold: part of a story told in 3+ sessions (yes/no) | yes |
| 3 | share of its 5 tries that were free / cued / no recall | no: from this patient's tries |
| 1 | asked flag: 1 if the carer asked about it | no |

A memory nobody asked about has 0, 0, 0, 0 in the last four, so "never asked" and "asked, nothing came back" (0, 0, 1, 1) look different. The memory's id is never a number in the table, because ids are in age order and would give the age away.

**Retold and mentions help by construction.** The simulator makes retold memories tougher, so these features are predictive because of how we built the damage. They stay in (a carer knows which stories a person keeps telling), but this is not a finding.

### The two models

Both have two graph layers, so a memory hears from memories up to two links away, and both end in 3 scores per memory.

- **GCN** (`MemoryGCN`, Kipf & Welling): each layer averages a memory with its neighbours, then applies one learned weight table. A memory with 8 neighbours is only about 1 part in 9 of that average, so its own tries get diluted.
- **GraphSAGE** (`MemorySAGE`, Hamilton et al. 2017): each layer keeps the memory and the average of its neighbours apart, with **two** learned weight tables. The model learns how much to rely on the memory itself and how much on its neighbours, separately for each kind of input. This fixed the GCN being worse than simply counting an asked memory's tries.

### Training

- **Patients:** 50 per block, split by patient as above: 30 to train, 10 to check (validation), 10 to test, each at all three severities (90 / 30 / 30 graphs).
- **Loss:** cross-entropy, weighted by how rare each label is in the training patients (accessible 0.66, hard 1.28, lost 1.42), so the model can't do well by only saying "accessible".
- **Stopping:** after every round over the training patients, the model is scored on the validation patients (macro-F1 on unobserved memories). The best version is kept, and training stops after 30 rounds without improvement. Test patients are never used for this.
- **Same seed, same result:** the random seed is set before the model is built.
- **Tuned:** on the validation patients, see "Tuning" below. The defaults are hidden size 64, dropout 0.5, learning rate 0.001 and weight decay 0.0005.
- **Severity is not given to the model.** It has to work it out from the tries.

### Scores

All on the test patients, separately for **unobserved** (the real test), **observed** and all memories:
- **macro-F1** (main): the F1 of each label, averaged so every label counts equally;
- **recall** per label, especially **hard to reach** (how many truly hard memories the model finds);
- balanced accuracy, accuracy, and the confusion matrix;
- unobserved macro-F1 per severity.

The whole experiment is repeated over **5 seed blocks** of new patients (0–49, 1000–1049, …, 4000–4049) and reported as mean ± std over the blocks.

### How to run it

```bash
python src/run_gcn.py                          # GCN, leak 0.3, 5 blocks (about 1 minute)
python src/run_gcn.py --model sage             # GraphSAGE
python src/run_gcn.py --model sage --leak 0.6  # damage spreads more strongly
python src/run_gcn.py --model sage --random-damage   # the random-damage control
```

It prints every block, the mean ± std of every score and the summed confusion matrix, and appends one row per block to **`results/task_a.csv`** (with the date and code version). Checkpoints go to `outputs/gcn/` (not committed).

### Results on Calvin (tuned settings, 31 October 2026, mean ± std over 5 blocks, test patients)

| | GCN | **GraphSAGE** |
|---|---|---|
| **Unobserved macro-F1, leak 0.3** | 0.692 ± 0.004 | **0.745 ± 0.014** |
| Unobserved recall on hard to reach, leak 0.3 | 0.57 | **0.66** |
| Observed macro-F1, leak 0.3 | 0.828 | **0.891** |
| **Unobserved macro-F1, leak 0.6** | 0.740 ± 0.011 | **0.779 ± 0.012** |
| Unobserved recall on hard to reach, leak 0.6 | 0.65 | **0.71** |
| Random-damage control, unobserved | 0.417 ± 0.014 | 0.408 ± 0.018 |

GraphSAGE per severity (unobserved, leak 0.3): mild 0.70, medium 0.73, severe 0.78. For scale: always guessing the most common label gives 0.22. The baselines are in "Baselines" below.

GraphSAGE confusion matrix (unobserved, leak 0.3, summed over 5 blocks; rows = truth; from the untuned run of 30 October, which scored 0.738):

| | said accessible | said hard | said lost |
|---|---|---|---|
| truly accessible | **6,638** | 1,228 | 169 |
| truly hard | 755 | **2,666** | 801 |
| truly lost | 81 | 877 | **3,135** |

**What this shows:**
- On memories nobody asked about, GraphSAGE gets about 3 in 4 right and finds about two thirds of the hard-to-reach ones. Its mistakes are almost always one step off (hard ↔ accessible, hard ↔ lost); accessible and lost are rarely mixed up.
- It does better when damage spreads more (leak 0.6), as expected: neighbours then say more about a memory.
- **The random-damage control stays near chance** (0.40), for both models. There, the same damage sits on random memories, so age, links and spreading say nothing. GraphSAGE's gain over the GCN shows up only on realistic damage, so it comes from learning the simulator's patterns, not from a leak.
- On asked memories, GraphSAGE (accuracy 0.90) now beats simply counting their tries (about 0.88).
- The validation patients prefer GraphSAGE by the same margin (0.751 vs 0.693 at leak 0.3), so it wasn't picked by looking at the test patients.

**How much of the score comes from the links:** GraphSAGE with every link removed gets 0.662 at leak 0.3, against 0.745 with them, so the links add about 0.08. The best baseline, logistic regression on a memory's own features and the mean of its neighbours', gets 0.709, which beats the GCN (0.692) but not GraphSAGE. See "Baselines" below.

---

## Task 2: which links still work, and which cue to try

**Files:** [src/link_data.py](src/link_data.py) (model inputs), [src/link_model.py](src/link_model.py) (the model), [src/link_train.py](src/link_train.py) (training, scores, cue ranking), [src/run_links.py](src/run_links.py) (the whole experiment)
**Tests:** `tests/test_link_*.py`, [tests/test_run_links.py](tests/test_run_links.py)

**The task.** For every one of the 540 healthy links, score how likely it still works in this patient (1 = working, 0 = broken). Then, for every hard-to-reach memory, the link with the highest score is **the cue to try**. This predicts the hidden state of links that exist on the healthy map. It does not look for new links.

### What the model sees

- **The same memory table as task 1** (the 395 numbers per memory, with the tries of the asked memories) and the healthy links.
- **Six numbers per link:** whether it is a conversation, term and topic link (three yes/no flags), then the weight of each type. Term weights can exceed 10, so they are divided by the largest term weight in the map to lie in 0–1.
- **Not given:** the simulator's combined link weight. It is the simulator's own formula, so giving it would make links predictable by construction. Never given: which links broke, link strengths, damage, cues, chain lengths.

### The model

`LinkScorer` is a **separate model** from task 1 (ground rule 4), with its own two GraphSAGE layers. They turn each memory into 64 numbers. For a link between memories a and b, a small network reads a's and b's numbers (combined so the order of a and b doesn't matter) together with the link's six numbers, and gives one score: the chance the link still works.

### Training and scores

The same as task 1: 50 patients per block (30 / 10 / 10, all severities together), 5 seed blocks, the random seed set before the model is built, and test patients used once at the end.
- **Loss:** binary cross-entropy, with working and broken links weighted so they count equally (from the training patients only).
- **Stopping:** best validation ROC-AUC on unobserved links, patience 30.
- **ROC-AUC:** pick a working link and a broken one at random; how often does the working one get the higher score? 0.5 = guessing, 1 = perfect.
- **Average precision (AP):** how pure the top of the ranking is. Read it next to the share of links that work, which is what random scores would get.
- Links are scored separately as **unobserved** (neither end was asked about, the real test) and **observed** (an end was asked, so its tries say a lot).

### The cue ranking (hit@1)

For every **truly** hard-to-reach memory of a test patient, take its links to memories outside its own story and pick the highest-scored one. It is a **hit** when:
1. that link really works, and
2. the memory at the other end is accessible, or hard but one step closer to an accessible one.

In other words, following that cue leads back to something the person can recall. Any such cue counts, not only the one the simulator picked. A memory with no working cue among its own links can't be hit by any ranking, so it is left out of hit@1 (only 0.4% at leak 0.3). Measured on the true hard memories, so it scores the link model on its own, not task 1's mistakes.

hit@1 is a report card only: it is never used in training, and validation stops on ROC-AUC, not on hit@1.

**Two ways to rank the candidates:**
1. **By link score alone:** the link model's chance that the link works.
2. **With task 1:** link score × task 1's predicted chance that the memory at the other end is accessible. The link model only learns "does the link work?", but a good cue also has to lead to something the person can recall, and that is exactly what task 1 predicts. If the two are roughly independent, the chance that both hold is their product.

For the second way, `run_links.py` trains a task 1 GraphSAGE model on the same training and validation patients, with the same settings and seed as `run_gcn.py --model sage` (checked: the weights come out identical in all 5 blocks). It only uses task 1's **predictions**, never the true labels. Neither model is changed: the product is a fixed formula applied after training, chosen in advance and not tuned on test patients.

### End to end: both models together

hit@1 above still tells the models which memories are truly hard. A carer wouldn't know that. In the end-to-end version, the two models are used the way a carer would use them:
1. Task 1 says which memories are hard ("hard" is its most likely label).
2. For each of those, task 2 suggests a cue, ranked by link score × task 1's P(other end accessible).

Three numbers, each also for unobserved memories only:
- **Hit rate:** of the truly hard memories (that have a valid cue), the share that task 1 calls hard **and** whose suggested cue is valid. A hard memory that task 1 misses counts as a miss. It uses the same denominator as hit@1, so the gap shows what task 1's mistakes cost.
- **Coverage:** of the truly hard memories, the share task 1 calls hard at all.
- **Precision:** of the memories task 1 calls hard, the share whose suggested cue really brings them back. The rest are truly accessible (a hint isn't needed, but does no harm) or truly lost (no hint can work).

### How to run it

```bash
python src/run_links.py                    # leak 0.3, 5 blocks (about 3–4 minutes)
python src/run_links.py --leak 0.6
python src/run_links.py --random-damage    # the random-damage control
```

It prints every block and the mean ± std of every score, and appends one row per block to **`results/task_b.csv`**. Checkpoints go to `outputs/links/` (not committed).

### Results on Calvin (tuned settings, 31 October 2026, mean ± std over 5 blocks, test patients)

| | Leak 0.3 | Leak 0.6 | Random-damage control |
|---|---|---|---|
| **ROC-AUC, unobserved links** | **0.948 ± 0.004** | **0.966 ± 0.003** | 0.677 ± 0.022 |
| ROC-AUC, unobserved links, per severity (mild / medium / severe) | 0.95 / 0.94 / 0.95 | 0.97 / 0.96 / 0.97 | 0.55 / 0.57 / 0.58 |
| AP, unobserved links (share working) | 0.973 (0.65) | 0.983 (0.67) | 0.675 (0.53) |
| ROC-AUC, observed links | 0.980 | 0.988 | 0.874 |
| hit@1 by link score alone, all true hard memories | 0.863 ± 0.015 | 0.839 ± 0.014 | 0.664 ± 0.029 |
| hit@1 by link score alone, unobserved hard memories | 0.857 | 0.825 | 0.658 |
| **hit@1 with task 1, all true hard memories** | **0.918 ± 0.007** | **0.928 ± 0.008** | 0.688 ± 0.007 |
| hit@1 with task 1, unobserved hard memories | 0.918 | 0.927 | 0.680 |
| **End to end: hit rate, all memories** | **0.644 ± 0.035** | **0.678 ± 0.019** | 0.268 ± 0.023 |
| End to end: hit rate, unobserved memories | 0.613 | 0.652 | 0.198 |
| End to end: coverage (all / unobserved) | 0.691 / 0.656 | 0.721 / 0.692 | 0.394 / 0.309 |
| End to end: precision (all / unobserved) | 0.560 / 0.521 | 0.614 / 0.579 | 0.263 / 0.188 |
| Unobserved memories called hard are truly accessible / hard / lost | 26 / 56 / 18% | 21 / 62 / 18% | 44 / 30 / 26% |

The share of working links per severity matches the simulator: 85 / 69 / 42% (mild / medium / severe) at leak 0.3.

**What this shows:**
- **Telling working links from broken ones is easy here** (ROC-AUC 0.95). That is mostly by construction: a link breaks when its two memories are damaged, and damage follows age, which the model sees. A link touching an erased memory is always broken.
- **No sign of a leak.** On random damage, the within-severity ROC-AUC drops to 0.55–0.59, close to guessing. The pooled 0.68 is higher because the model can still tell how severe a patient is from the tries, and severe patients have more broken links.
- **By link score alone, the top-ranked link is a working cue for about 6 in 7 hard memories** (hit@1 0.86). But a plain logistic regression gets almost the same (0.85), so on its own this is not a win for the graph model. See "Baselines" below.
- **By link score alone, hit@1 is a bit lower at leak 0.6 even though the link scores are better.** The link model ranks links only by "does it still work?". When damage spreads more, more of a hard memory's working links lead to other hard memories, which don't count as a cue. In the untuned run of 30 October, 70% of its misses were like this. Example from that run (patient 40, medium): memory 30's top link (score 0.98) works but leads to hard memory 31, while three links to accessible memories scored 0.92–0.96.
- **Adding task 1 fixes most of that:** hit@1 rises to **0.92–0.93** at both leaks (+0.06 at leak 0.3, +0.09 at leak 0.6), and now leak 0.6 is no longer lower. For memory 30: link to 31 is 0.98 × 0.75 = 0.73, link to 23 is 0.96 × 1.00 = 0.96, so 23 (accessible) is now picked. On random damage it barely helps (0.66 → 0.69), as expected, since task 1 itself is weak there.
- **End to end, about 6 in 10 truly hard memories get a working cue** (hit rate 0.64 at leak 0.3, 0.61 for unobserved memories). The drop from 0.92 comes almost entirely from **task 1 not finding the hard memories**: it finds 69% of them (coverage, close to task 1's own recall on hard). When it does find one, the suggested cue works about 93% of the time (0.644 / 0.691).
- **Of the memories task 1 calls hard, a bit over half get a working cue** (precision 0.56). Among the unobserved ones it calls hard, 56% really are hard, 26% are accessible (an unneeded hint, but no harm done), and 18% are lost (no hint can work).
- **So the weak link is task 1's hard-to-reach class, not the cue.** Improving task 1's recall and precision on hard is what would raise the end-to-end score.

**What this does not show yet:**
- **Whether a learned combination does better** than the fixed product, for example feeding task 1's predictions into the link model, or training with a ranking loss.

---

## Baselines

**Files:** [src/baselines_task1.py](src/baselines_task1.py), [src/baselines_task2.py](src/baselines_task2.py) (the baselines), [analysis/experiments.py](analysis/experiments.py) (tunes and tests them), [analysis/report_results.py](analysis/report_results.py) (the report tables and figures)
**Tests:** [tests/test_baselines.py](tests/test_baselines.py)
**Results:** [outputs/report/results.md](outputs/report/results.md) (both tables), `outputs/report/*.pdf` / `*.tex` (figures and LaTeX tables), raw rows in `results/task_a.csv` and `results/task_b.csv`

The graph models only mean something if they clearly beat simpler methods. Every baseline gets **the same simulated patients, the same inputs, the same scores and the same tuning budget** (16 settings on the validation patients at leak 0.3, then reused unchanged) as the graph models, and its rows go into the same results files.

**How the code works.** Each baseline is a `fit_xxx(train, val)` function. It learns what it needs from the training patients and returns a `predict(patient)` function (task 1: one label per memory) or a `score(patient)` function (task 2: one score per healthy link). `analysis/experiments.py` loops over the 5 seed blocks, fits every baseline and scores it exactly like `run_gcn.py` / `run_links.py` do.

```bash
python analysis/experiments.py tune                   # task 1, pick settings on validation patients
python analysis/experiments.py test                   # task 1, test patients, leak 0.3
python analysis/experiments.py test --leak 0.6
python analysis/experiments.py test --random-damage
python analysis/experiments.py tune --links           # the same for task 2
python analysis/experiments.py test --links
python analysis/report_results.py                     # tables and figures in outputs/report/
```

### Task 1 baselines

From the least to the most information:

| Baseline | What it does, in plain words |
|---|---|
| Majority | Says the most common training label (accessible) for every memory |
| Recency | Two cut points on age: one side accessible, the middle hard, the other side lost. The cut points are the best pair on the training patients |
| Degree | The same two cut points, on a memory's number of links. This is the Step 0 check from the plan |
| Lookup | Each memory's most common label over the training patients. Every patient shares Calvin's map, so this measures how far "remembering which memories usually get lost" goes |
| Label propagation | Turns each asked memory's tries into a label (mostly free → accessible, cued → hard, none → lost; a tie goes to hard), then spreads those labels along the links (Zhou et al.). No features, no training. The required traditional graph method |
| Logistic regression, random forest | A memory's own 395 numbers, no links |
| GraphSAGE without links | The task 1 GraphSAGE with every link removed, trained the same way |
| Logistic regression + neighbours | A memory's own numbers next to the average of its neighbours' numbers. Linear, but it sees the links |

Results (unobserved macro-F1, test patients, mean ± std over 5 blocks; recall on hard at leak 0.3):

| | Leak 0.3 | Recall hard | Leak 0.6 | Random damage |
|---|---|---|---|---|
| Majority | 0.220 ± 0.004 | 0.00 | 0.218 ± 0.006 | 0.220 ± 0.003 |
| Recency | 0.512 ± 0.006 | 0.41 | 0.488 ± 0.011 | 0.335 ± 0.020 |
| Degree | 0.455 ± 0.004 | 0.46 | 0.461 ± 0.005 | 0.349 ± 0.007 |
| Lookup | 0.644 ± 0.007 | 0.38 | 0.665 ± 0.011 | 0.246 ± 0.011 |
| Label propagation | 0.503 ± 0.009 | 0.21 | 0.543 ± 0.011 | 0.389 ± 0.011 |
| Logistic regression | 0.660 ± 0.008 | 0.57 | 0.678 ± 0.007 | 0.341 ± 0.004 |
| Random forest | 0.660 ± 0.009 | 0.57 | 0.679 ± 0.007 | 0.343 ± 0.003 |
| GraphSAGE without links | 0.662 ± 0.010 | 0.56 | 0.679 ± 0.007 | 0.352 ± 0.008 |
| Logistic regression + neighbours | 0.709 ± 0.005 | 0.60 | 0.733 ± 0.006 | 0.373 ± 0.005 |
| GCN | 0.692 ± 0.004 | 0.57 | 0.740 ± 0.011 | **0.417 ± 0.014** |
| **GraphSAGE** | **0.745 ± 0.014** | **0.66** | **0.779 ± 0.012** | 0.408 ± 0.018 |

**What this shows:**
- **The links add about 0.08.** The same GraphSAGE without links gets 0.662, with them 0.745. Without links, GraphSAGE, logistic regression and a random forest all land at 0.66, so that is about what a memory's own numbers can give.
- **Step 0 passes:** the degree rule (0.455) is far below the graph models.
- **Only GraphSAGE clearly beats the best baseline.** Logistic regression + neighbours (0.709) beats the GCN at leak 0.3 (0.692) and is close at leak 0.6 (0.733 vs 0.740). GraphSAGE is ahead of it at both (+0.04).
- **Lookup gets 0.644 without looking at a single feature,** only by remembering each memory's usual fate. That is the "one person, shared map" limit in numbers: the features-only models (0.660) are barely better than memorising.
- **Label propagation is weak** (0.503, recall on hard 0.21). It only spreads the asked memories' tries and ignores age and text. With its tuned spread strength (alpha 0.1), an unasked memory mostly copies the label of its nearest asked memories, and a neighbour's state is a poor guess for a memory's own (only memories with no asked memory in reach, such as the 2 unlinked ones, fall back to "accessible").
- **On random damage everything drops to 0.22–0.42,** as it should.

### Task 2 baselines

| Baseline | What it does, in plain words |
|---|---|
| Random link | A random score. The floor |
| Strongest healthy link | The sum of the link's three type weights: the guess a carer would make from the healthy map |
| Busiest neighbour | The number of links at both ends added up, so a hard memory tries its busiest neighbour |
| Old ends | Minus the sum of both ends' ages: older memories take less damage, so a link between two old memories more likely works |
| Logistic regression | The 6 link numbers next to the lowest and highest value over both ends of every memory number except the text, and of the number of links |

Results (test patients, mean ± std over 5 blocks; ROC-AUC on unobserved links, hit@1 on all true hard memories):

| | AUC, leak 0.3 | hit@1, leak 0.3 | AUC, leak 0.6 | hit@1, leak 0.6 | AUC, random | hit@1, random |
|---|---|---|---|---|---|---|
| Random link | 0.500 ± 0.004 | 0.438 ± 0.017 | 0.500 ± 0.003 | 0.407 ± 0.013 | 0.499 ± 0.002 | 0.460 ± 0.010 |
| Strongest healthy link | 0.549 ± 0.011 | 0.475 ± 0.017 | 0.538 ± 0.011 | 0.466 ± 0.013 | 0.559 ± 0.011 | 0.547 ± 0.010 |
| Busiest neighbour | 0.662 ± 0.005 | 0.566 ± 0.014 | 0.687 ± 0.004 | 0.533 ± 0.017 | 0.488 ± 0.012 | 0.461 ± 0.028 |
| Old ends | 0.722 ± 0.011 | 0.643 ± 0.014 | 0.697 ± 0.011 | 0.560 ± 0.013 | 0.493 ± 0.020 | 0.449 ± 0.020 |
| Logistic regression | 0.845 ± 0.010 | 0.853 ± 0.008 | 0.849 ± 0.008 | **0.855 ± 0.010** | 0.572 ± 0.011 | 0.682 ± 0.016 |
| Link model | **0.948 ± 0.004** | 0.863 ± 0.015 | **0.966 ± 0.003** | 0.839 ± 0.014 | **0.677 ± 0.022** | 0.664 ± 0.029 |
| **Link model × P(accessible)** | | **0.918 ± 0.007** | | **0.928 ± 0.008** | | **0.688 ± 0.007** |

**What this shows:**
- **The link model is far better at telling working links from broken ones** (ROC-AUC 0.948 vs 0.845 for the best baseline).
- **But for picking a cue, the link model alone ties logistic regression** (0.863 vs 0.853 at leak 0.3, and logistic regression is slightly ahead at leak 0.6 and on random damage). Only the product with task 1's P(accessible) clearly wins (0.918 / 0.928). So the credit for good cues goes to **both models together**, not the link scorer alone.
- **A random link already hits 0.44,** because most hard memories have several working links. The carer's strongest healthy link (0.475) is barely better than random: the healthy map alone says little about which link survived.
- **Old ends beats busiest neighbour,** because damage follows age. Both drop to chance on random damage.

---

## Explainability

**The question.** Does the task 1 model make its predictions by following the rules we built the simulator on? The simulator knows why each memory got its label, GNNExplainer tells us what the model relied on, and we check whether the two match. Three steps: (1) the simulator's answer key, (2) GNNExplainer on the task 1 GraphSAGE, (3) compare, plus a shuffle test of the inputs. **All three are built** (block 0 only; leak 0.3 and 0.6).

**The answer, rule by rule** (block 0, leak 0.3; details in step 3):

| Simulator rule | Does the model use it? | Evidence |
|---|---|---|
| 1. Newer memories get more damage | **yes** | shuffling age changes 28% of labels, the most of any input |
| 2. Retold memories are tougher | **yes** | shuffling retold changes 19% |
| 2b. Route toughness (switched **off**) | **correctly no** | shuffling route changes 5%: the negative control passes |
| 3. Damage spreads along links | **yes** | the links add 0.08 macro-F1 (GraphSAGE with vs without links); at leak 0.6 the model leans more on its neighbours' tries (0.26) and less on age (0.19) |
| 4. Hard = a working chain to a recallable memory | **partly** | taking a memory's decisive links off changes its label 44% of the time, against 20% for as many of its other links |
| (not a rule) the memory's text | yes, 19% | it tells the model which memory it is on Calvin's one shared map (like the lookup baseline) |

**What each tool contributed.** Our own tests (taking links off, shuffling inputs) answer the rule-level question. GNNExplainer, once made pickier, shows *how* the model follows rules 3 and 4: it leans on its links to **asked** neighbours, whose tries are evidence of the damage nearby. But it can't single out the link that caused a label, and its input scores are wrong (route 0.62). Without the simulator's answer key, GNNExplainer alone would have given a misleading picture.

### Step 1: the answer key

**Files:** [src/explain_truth.py](src/explain_truth.py) (the answer key), `Simulator.labels_without` in [src/simulator.py](src/simulator.py), [analysis/decisive_links.py](analysis/decisive_links.py) (what it looks like on Calvin)
**Tests:** [tests/test_explain_truth.py](tests/test_explain_truth.py)

**Why not "seed / spread / cut off" per memory (the first plan).** About 70% of a memory's damage arrives through spread at leak 0.3 (88% at 0.6), for 96–99% of memories. That label would say "spread" for nearly everyone.

**The answer key: decisive links.** Remove one link from the map, run the same patient again (same starting damage, toughness, damage level and erase threshold), and see whose label changes. A link is **decisive** for a memory when removing it changes that memory's label. Example (patient 0, medium, leak 0.3): hard memory 43, *"Calvin enjoys cruising around in his car"*, has 6 links. Only removing the one to accessible memory 19 (*"long drives to relax"*) changes it, to lost. Its link to accessible memory 7 is too weak to work as a cue.

On Calvin (`python analysis/decisive_links.py`, 10 patients per severity, about 0.4 s per patient):

| leak 0.3 | mild | medium | severe |
|---|---|---|---|
| hard memories with a decisive link | 60% | 48% | 46% |
| lost memories with a decisive link | 45% | 34% | 27% |
| accessible memories with a decisive link | 9% | 10% | 12% |
| decisive links within the model's reach (own link or a neighbour's) | 98% | 87% | 88% |

- **The key is small:** a memory with decisive links has 1 or 2 (median) of its ~8.
- **Not only its own links:** 54–72% of decisive links are the memory's own, most others are a neighbour's link (distance 1). A two-layer model sees both, so 84–98% are within its reach.
- **Removing a link can help too:** a lost memory becomes hard in 16–31% of the changes, when the removed link carried damage in.
- At leak 0.6 more memories have one (hard 57–70%), and more of them sit further out.

**For features** the answer key comes from the simulator's rules: age, `retold` and the tries should matter (they drive or read out the damage), route should not matter at all (route toughness is off), and the text has no direct effect.

**This is hidden truth,** like the labels: only used to score explanations, never as a model input. It works only for realistic damage (`labels_without` refuses the random control, whose shuffle can't be repeated). `run` now also returns `seed_damage`; checked that Calvin's patients are unchanged (labels, link labels, tries and damage identical for 30 patients).

### Step 2: GNNExplainer

**Files:** [src/explain_model.py](src/explain_model.py) (the explainer and helpers), [src/run_explain.py](src/run_explain.py) (the run)
**Tests:** [tests/test_explain_model.py](tests/test_explain_model.py)

```bash
python src/run_explain.py               # block 0, leak 0.3, about 13 minutes
python src/run_explain.py --leak 0.6
```

**What it does.** Trains the tuned task 1 GraphSAGE exactly like `run_gcn.py --model sage` (checked: same best epoch 102 and validation score 0.7586 on this machine; Jari's 0.7554 is the same model on another machine). In each of the 30 test patients of the block it picks 3 unasked memories per label that the model gets right (270 memories), and explains each with 3 explainer seeds (810 explanations). For each one GNNExplainer gives a score from 0 to 1 per link direction and per input number of every memory. Saved with the model to `outputs/explain/sage_leak<leak>/block<seed>/explanations_<split>_edge<edge_size>.pt` (not committed); the model is trained once and reused.

**Settings.** PyG 2.8 `Explainer`, explaining the model's own prediction (`explanation_type="model"`), 500 training rounds per memory, cost per kept link `EDGE_SIZE` = 0.05 (chosen in step 3; PyG's default is 0.005). With the default, two explainer seeds share 32% of their top 3 links at 100 rounds and 43% at 500, the same at 1000 (a random pick would share about 13%), so 500 it is; with 0.05 they share 73%. Step 3 averages the 3 seeds.

**First results (block 0, leak 0.3, PyG's default edge_size 0.005; step 3 makes it pickier):**

| | accessible | hard | lost |
|---|---|---|---|
| age | 0.19 | 0.65 | 0.75 |
| mentions | 0.81 | 0.25 | 0.37 |
| retold (retold memories only) | 0.79 | – | – |
| route (its own route column) | 0.79 | 0.57 | 0.55 |
| text | 0.29 | 0.47 | 0.35 |

(mean score of the memory's own inputs, counting only inputs that are not 0)

- **Own links matter most:** a memory's own links score 0.66 on average, its neighbours' links 0.10. Own links to asked neighbours score a bit higher than to unasked ones (0.72 vs 0.64).
- **But GNNExplainer barely ranks a memory's own links.** In 49% of memories every own link scores above 0.9 (median spread 0.015). Example (patient 40, medium): hard memory 86 has 13 links scoring 0.94–0.97; its one decisive link (to accessible memory 12) is 12th. This is also why the top 3 are unstable between seeds.

**Read these scores with care:**
- **An input that is 0 always scores 0.** GNNExplainer scores an input by dimming it, so the tries of an unasked memory, `retold` of a memory told once and three of the four route columns can't score. `group_scores` only counts inputs that are not 0.
- **Small inputs score low too.** Dimming a small number changes little: age is session / 30, so old memories (mostly accessible) score low on age. The age row says as much about the size of the number as about the model.
- **Route scores high, but route has no effect in the simulator** (route toughness is off). Either the model uses route as a stand-in (musical memories overlap with the retold important episodes for Calvin) or this is the same size effect. Step 3 has to check this with a test that doesn't depend on the size of the number.

### Step 3: scoring the explanations

**Files:** [src/tune_explainer.py](src/tune_explainer.py) (how picky GNNExplainer is), [src/score_explanations.py](src/score_explanations.py) (the scores)
**Tests:** [tests/test_score_explanations.py](tests/test_score_explanations.py)
**Results:** `results/tuning_explainer.csv`, `results/explain.csv` (one row per number)

```bash
python src/tune_explainer.py                 # choose edge_size on validation patients (~17 min)
python src/run_explain.py                    # explain the test memories with it (~13 min)
python src/score_explanations.py --sanity    # score them (~5 min)
python src/run_explain.py --leak 0.6         # the same at leak 0.6 (same edge_size)
python src/score_explanations.py --leak 0.6 --sanity
```

**Making GNNExplainer pickier.** Its cost per kept link (`edge_size`, PyG default 0.005) was too low: with ~90 link directions in reach, keeping them all costs about 0.4, less than a less sure prediction. On validation patients (90 memories, 2 seeds) we tried 5 values and kept the one whose top links the model needs most (**necessity**: take the top links off the map and count how often the model changes its label). This uses the model only, never the answer key.

| edge_size | top 1 / 2 / 3 taken off: label changes | stability (top 3 shared between seeds) |
|---|---|---|
| 0.005 (default) | 0.02 / 0.08 / 0.13 | 51% |
| 0.02 | 0.01 / 0.07 / 0.14 | 76% |
| **0.05 (chosen)** | **0.07 / 0.16 / 0.32** | **70%** |
| 0.2 | 0.07 / 0.08 / 0.04 | 43% |
| 0.5 | 0.01 / 0.01 / 0.02 | 25% |

Taking off 3 random links the model can see changes 4%.

**Results on the test patients** (block 0, leak 0.3, 270 memories, edge_size 0.05, scores averaged over 3 explainer seeds; every score next to a random pick and **"own links first"**, a memory's own links in random order, then its neighbours'):

**1. Are the explanations honest?** (share of memories whose label changes when the top k links are taken off)

| | top 1 | top 2 | top 3 |
|---|---|---|---|
| **GNNExplainer** | **0.09** | **0.18** | **0.33** |
| own links first | 0.08 | 0.17 | 0.25 |
| random | 0.02 | 0.03 | 0.03 |

Yes: GNNExplainer's top links are the ones the model needs, more than a simple rule picks (at the default 0.005 it was only 0.16 for the top 3). The model rarely depends on one link: taking off the top one changes only 9% of labels, since GraphSAGE averages over all neighbours.

**Does the model notice the true cause?** Taking a memory's decisive links off changes its label for **44%** of the 70 memories that have one, against **20%** for as many random own links and 7% for as many random links it can see. So the model is about twice as sensitive to the links that truly decide a memory's state as to its other own links. It learned something of the cause, without ever seeing which links work.

**2. Does GNNExplainer find the decisive links?** (70 memories with a decisive link the model can see)

| | hit@1 | ROC-AUC | hit@1 hard | hit@1 lost |
|---|---|---|---|---|
| GNNExplainer | 0.36 | 0.84 | 0.32 | 0.39 |
| **own links first** | **0.50** | **0.91** | **0.45** | **0.57** |
| random | 0.13 | 0.55 | 0.08 | 0.21 |

Among a memory's own links only (58 memories): GNNExplainer 0.29, random 0.28.

No: GNNExplainer beats random but **not** the simple "own links first" rule, and among a memory's own links it is no better than chance. So it tells us "the model uses the memory's own links" and little more about which one.

**Why the two disagree: the model reasons from evidence, the simulator from causes.** GNNExplainer scores a memory's own links to **asked** neighbours 0.56 and to unasked ones 0.23. An untrained model shows none of this (0.03 and 0.03), so it's learned: the model leans on the neighbours whose tries it can see, which tell it how damaged that part of the map is. The decisive links are something else: the chains back to an accessible memory, and the links that carry damage in. A neighbour's tries are evidence about a memory; they are rarely its cause.

**3. Which inputs does the model use?** Shuffling one group between memories (the tries only between asked memories), counting the unasked memories whose label changes. This doesn't depend on the size of the numbers:

| input | label changes when shuffled | GNNExplainer's score | what the simulator says |
|---|---|---|---|
| age | **0.28** | 0.56 | drives damage (rule 1) |
| tries (of asked memories) | **0.23** | – | read out the damage |
| retold | 0.19 | 0.79 | toughness (rule 2) |
| text | 0.19 | 0.38 | no direct effect |
| mentions | 0.05 | 0.45 | goes with retold, no own effect |
| route | 0.05 | 0.62 | **no effect** (route toughness is off) |

- **The model uses what the simulator uses:** age, the tries and retold, and barely route or mentions. Route, the negative control, passes.
- **It also uses the text (0.19)**, which has no direct effect in the simulator. That fits the lookup baseline: every patient shares Calvin's map, so the text tells the model which memory it is, and so its usual fate.
- **GNNExplainer's input scores mislead:** route gets 0.62 and mentions 0.45 though shuffling them barely matters. Don't use GNNExplainer's input scores in the report; use the shuffle test.

**4. Sanity check.** An untrained model's explanations rank links with a correlation of 0.44 with the trained model's, but give every link about 0.03 and show no asked-neighbour preference. The correlation comes from the map's shape (own links above neighbours' links); what the explanations say about which links matter comes from training.

**Leak 0.6 and the default setting, side by side** (block 0, test patients):

| | leak 0.3, default 0.005 | **leak 0.3, 0.05** | leak 0.6, 0.05 |
|---|---|---|---|
| honest: top 3 taken off → label changes (own links first / random) | 0.16 (0.25 / 0.03) | **0.33** (0.25 / 0.03) | 0.35 (0.26 / 0.06) |
| decisive links taken off → label changes (random own links) | 44% (20%) | 44% (20%) | 54% (34%) |
| hit@1, GNNExplainer / own links first / random | 0.13 / 0.50 / 0.13 | 0.36 / 0.50 / 0.13 | 0.41 / 0.41 / 0.06 |
| ROC-AUC, GNNExplainer / own links first | 0.81 / 0.91 | 0.84 / 0.91 | 0.78 / 0.88 |
| hit@1 hard, GNNExplainer / own links first | 0.08 / 0.45 | 0.32 / 0.45 | **0.47 / 0.34** |
| hit@1 among own links, GNNExplainer / random | 0.26 / 0.28 | 0.29 / 0.28 | 0.38 / 0.35 |
| own links to asked / unasked neighbours | | 0.56 / 0.23 | 0.51 / 0.23 |
| shuffled → label changes: age / tries / retold / text / mentions / route | | 0.28 / 0.23 / 0.19 / 0.19 / 0.05 / 0.05 | 0.19 / 0.26 / 0.20 / 0.14 / 0.05 / 0.03 |
| sanity: rank correlation with an untrained model | | 0.44 | 0.28 |
| memories with a decisive link the model can see | 70 | 70 | 93 |

- **At PyG's default, GNNExplainer is no better than random** at finding a decisive link (hit@1 0.13 for both). Making it pickier on validation patients is what makes it useful at all.
- **At leak 0.6 (damage spreads more), H3 holds only weakly:** for hard memories GNNExplainer's top link is decisive 47% of the time, against 34% for own links first. That's about 45 memories, so a few memories' difference. Overall it ties own links first (0.41).
- **With more spread, the model leans more on the neighbours' tries (0.26) and less on age (0.19),** as it should: a neighbour then says more about a memory.

**For the report, in short:** GNNExplainer (made pickier on validation patients) gives honest explanations, and the model is twice as sensitive to the truly decisive links as to its other links. But GNNExplainer doesn't pick out the decisive link better than "own links first": the model reasons from the evidence of asked neighbours, not from cue paths. Its input scores are unreliable (route); a shuffle test shows the model uses age, tries, retold and the text, like the simulator, except for the text (memorising the map).

---

## Tuning

Done on the `baselines` branch, so every model and every baseline gets the same tuning effort on the same patients.

**Rules, so the results stay valid:**
- **Chosen on validation patients only,** by validation macro-F1 on unobserved memories for task 1 and ROC-AUC on unobserved links for task 2. Test patients are used once, for the chosen setting only.
- **Tuned at leak 0.3**, then used unchanged at leak 0.6 and on the random control.
- **Same budget for every model:** 16 settings each, on all 5 seed blocks.

**The graph models.** `src/tune_gcn.py` (task 1) and `src/tune_links.py` (task 2) try the same 16 settings (hidden 64/128, dropout 0.2/0.5, learning rate 0.001/0.003, weight decay 0.0005/0.005) and append one row per setting and block to `results/tuning_task1.csv` and `results/tuning_task2.csv`.

| Model | Hidden | Dropout | Learning rate | Weight decay | Validation score |
|---|---|---|---|---|---|
| GraphSAGE (task 1) | 128 | 0.2 | 0.003 | 0.0005 | macro-F1 0.751 |
| GCN (task 1) | 64 | 0.2 | 0.003 | 0.0005 | macro-F1 0.693 |
| Link model (task 2) | 128 | 0.2 | 0.001 | 0.0005 | ROC-AUC 0.952 |

The defaults were already close: tuning changes the test scores by less than 0.01.

```bash
python src/tune_gcn.py --model sage
python src/tune_gcn.py --model gcn
python src/tune_links.py
```

**The baselines.** `python analysis/experiments.py tune` (task 1) and `tune --links` (task 2) give every baseline with settings 16 of them; the grids and the chosen settings are in `src/baselines_task1.py` and `src/baselines_task2.py`.

**One catch.** `run_links.py` trains its own copy of the task 1 GraphSAGE for the "with task 1" ranking and the end-to-end score, and it reuses the **link model's** options (`--hidden-dim`, `--dropout`, `--learning-rate`, `--weight-decay`). With the tuned link settings, that GraphSAGE uses learning rate 0.001 instead of task 1's 0.003 (validation macro-F1 0.744 instead of 0.751). Separate task 1 options in `run_links.py` (for example `--task1-learning-rate`) would fix this.

---

## Common questions

Short answers to questions that came up while going through the code. Numbers are Calvin's.

### What the model gets

**Does the model see a memory's damage?** No, in neither task. It sees the 5 tries of the 27 asked memories. The tries are random draws made from the damage, so they are a noisy view of it.

**Which memories are asked about?** 27 per patient (20% of 136), drawn at random from the 62 memories with a dataset question. Each patient gets a different 27, and a patient keeps the same 27 at every severity. The other 74 memories are never asked.

**Who does the asking?** The simulator, when it makes the patient. The model only reads the results, as the last 4 numbers of each memory's row (free, cued, no recall, asked flag; all 0 if not asked).

**How is one try made?**
1. If the memory is erased, the try is no recall.
2. Otherwise, the first roll is free recall. Its chance falls from about 100% to 0% as damage passes 0.4.
3. If that fails, the second roll is cued recall. Its chance is the chance that the carer's hint works.
4. If that fails too, the try is no recall.

Example (patient 0, medium): memory 53 has damage 0.515, so each try is free 9%, cued 39%, none 52%. Its 5 tries came back free, cued, none, none, none.

**Aren't the tries just the answer?** Nearly, for the asked memories: a rule on the tries alone is right for 84–91% of them. That is why scores are reported separately for unobserved memories. The other 109 memories have no tries at all.

**Does the model see which memories tell the same story?** No. It sees `retold` (part of a story told in 3+ sessions) and `mentions`, not which memories go together. The grouping (shared fate) is only used inside the simulator.

### Training, validation and test

**What are 90 / 30 / 30?** 30 / 10 / 10 simulated patients, each at mild, medium and severe. A patient's three severities stay in one split, because they are the same patient at a later stage.

**Are the true labels ever an input?** No. The true memory states and link states are only used to compute the loss on training patients, and to grade on validation and test patients.

**What is validation for?** After each training round, the model is scored on the validation patients without learning from them. The best version is kept, and training stops after 30 rounds without improvement. Test patients are used once, at the end.

**Is 30 training patients enough? Does it overfit?** This was measured with the GCN, before the carer-hint change. Train, validation and test scores were within 0.02 of each other, and the score barely improved after about 10 training patients. Every patient shares Calvin's map, so most of what can be learned is learned quickly.

**What is a seed block?** One full repeat of the experiment with 50 new patients (0–49, 1000–1049, …). Results are the mean ± std over 5 blocks.

### Settings and controls

**What is leak?** How strongly damage spreads along links (rule 3). In each of 5 rounds, a memory takes in a share (leak) of its neighbours' average damage. 0.3 is the default, and results are also reported at 0.6. Leak is not chosen because a model wins at it.

**What does the random-damage control show?** It uses the same damage values, shuffled onto random memories, so age and links say nothing. A model that learned the real patterns should drop to near chance there. If it still scored well, something would be leaking. Both tasks drop as expected.

### The models

**GCN or GraphSAGE?** A GCN layer averages a memory with its neighbours, so a memory with 8 neighbours is about 1 part in 9 of the average. GraphSAGE keeps "the memory itself" and "the average of its neighbours" apart, with a separate learned weight for each, so it can trust a memory's own tries when it has them. This is not a fixed 50/50 split.

**Why are task 1 and task 2 separate models?** Ground rule 4 of the plan: each task's result has to stand on its own.

### Task 2

**Link weight, strength, label: what is what?**

| | Meaning | Changes per patient? |
|---|---|---|
| link weight | how strongly two memories are associated on the healthy map | no |
| link strength | weight × (1 − damage of one end) × (1 − damage of the other) | yes (hidden) |
| link label | working if strength ≥ 0.2 and neither end is erased, otherwise broken | yes (the training answer) |

The model gets 6 numbers per link (which types it has and their weights), not the simulator's combined weight.

**How are the link labels used in training?** For each of the 540 links, the model's score (0 to 1) is compared with the label (1 or 0) with binary cross-entropy. A confident right answer costs almost nothing, and a confident wrong one costs a lot: a broken link scored 0.99 costs about 5.

**What is an "observed link"?** A link with at least one asked end. It is not an input. It is only used to report scores separately, like observed memories in task 1.

**Do the tries give the links away?** Partly, near asked memories. 95% of the links of a memory that came back 5 of 5 still work, and 3% of the links of a memory that never came back. But a link also depends on its other end and its weight, so the tries are not the whole answer.

**There are two kinds of "hint".**
- **The carer's hint** is part of how the simulator makes the tries. It is always the memory with the strongest healthy link.
- **The cue** is task 2's output: the top-ranked link of a hard memory, judged by hit@1.

**Is hit@1 used in training?** No. It is a report card on test patients. It is not compared with the simulator's own cue: any working link that leads to an accessible memory, or to a hard memory one step closer to one, counts.

**Why multiply by task 1's prediction?** The link model only learns "does the link work?". A good cue must also lead to a memory the person can recall, and that is what task 1 predicts. Multiplying the two is a fixed formula applied after training; no model learns it.

**What is "end to end"?** hit@1 tells the models which memories are truly hard. End to end, task 1 has to find them itself, then task 2 suggests their cue, which is how a carer would use the two. A hard memory task 1 misses gets no cue and counts as a miss. That's why it scores lower (0.64 vs 0.92): the cues are fine, but task 1 finds only about two thirds of the hard memories.

### Baselines

**Where are the baseline results?** [outputs/report/results.md](outputs/report/results.md) has both tables, every model and baseline side by side. The same tables as LaTeX and figures are in `outputs/report/`, and the raw rows in `results/task_a.csv` and `results/task_b.csv`. `python analysis/report_results.py` remakes them from the latest run of each model.

**Do the links actually help task 1?** Yes, by about 0.08: GraphSAGE gets 0.745 with the links and 0.662 with every link removed.

**Is the GCN better than a simple model?** Not clearly. Logistic regression on a memory's numbers plus its neighbours' average (0.709) beats the GCN (0.692) at leak 0.3. Only GraphSAGE beats every baseline.

**Why does lookup do so well without features?** Every patient shares Calvin's map, and damage follows age and importance, so the same memories tend to get lost in every patient. Lookup just remembers that. It would not work on a new person.

**Does the link model pick better cues than a simple model?** Alone, no: logistic regression on the link and end numbers gets almost the same hit@1 (0.85 vs 0.86). Multiplied with task 1's P(accessible), yes (0.92).

**Were the baselines tuned as hard as the graph models?** Yes: 16 settings each on the validation patients at leak 0.3, the same as the graph models. Baselines without settings (majority, recency, degree, lookup, the task 2 rules) have nothing to tune.

### Explainability

**What is a decisive link?** A link whose removal, in the same patient, changes a memory's label. The simulator can test this exactly by running the patient again without that link. It's the answer key GNNExplainer is scored against. The model never sees it.

**Why not label each memory "damaged by age / by spread / cut off", as first planned?** About 70% of almost every memory's damage comes through spread, so nearly every memory would get the same label.

**What does GNNExplainer do?** For one memory, it dims the links and inputs the model sees and looks for the smallest part that still gives the model's answer. The result is a score from 0 to 1 per link and per input. It explains the model, not the simulator.

**Why was GNNExplainer tuned, and isn't that cheating?** With PyG's default it kept almost every link (scores around 0.96), and its top link was decisive no more often than a random link. We made it pickier (`edge_size` 0.05), chosen on validation patients by how much the model needs the links it picks, never by the answer key, so the comparison stays fair.

**Did GNNExplainer fail?** Partly. Its explanations are honest (the model needs the links it picks), and it showed the model leans on asked neighbours. But it can't single out the decisive link better than "own links first", and its input scores are wrong (route). The rule-level answer comes from the link-removal and shuffle tests.

**Why can't it find the decisive link if the model reacts to it?** The model reasons from evidence: it can't see damage, so it looks at neighbours whose tries it can see. Decisive links are causes: chains back to an accessible memory, or links that carry damage in. Several links give the same evidence, so GNNExplainer has no reason to prefer the causal one.

**Why trust the shuffle test over GNNExplainer's input scores?** GNNExplainer scores an input by dimming it, so an input that is 0 always scores 0, and small inputs (the age of old memories) score low whatever the model does. Shuffling an input between memories doesn't depend on the size of the numbers.

**Is it based on enough data?** One seed block: 270 test memories at each leak, of which 70 (leak 0.3) and 93 (leak 0.6) have a decisive link the model can see. So there are no ± values yet, and the hard-memory result at leak 0.6 rests on about 45 memories.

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
  - The carer's hint is the strongest healthy link, skips tellings of the same story, and only helps when it leads to something the person can still recall; the hint changes only the tries, never the labels.
- [tests/test_adapter.py](tests/test_adapter.py): a frozen map loads back with every attribute, in the same order, and gives the same patient.
- `tests/test_gcn_data.py`: only asked memories get try numbers; hidden simulator values never enter the inputs; all severities of a patient stay in one split.
- `tests/test_gcn_model.py`: both models (GCN and GraphSAGE) give 3 scores per memory, learn, and handle memories without links; GraphSAGE keeps its own weight for the memory itself.
- `tests/test_gcn_train.py`, `tests/test_gcn_metrics.py`: class weights from training patients only; the best validation checkpoint is restored; observed and unobserved are scored apart.
- [tests/test_run_gcn.py](tests/test_run_gcn.py): the options, scores per severity, one full row per block, and the results file keeps one header.
- `tests/test_link_data.py`: link features in graph order with term weights in 0–1; targets match the simulator; the memory inputs are the same as task 1's; hidden values never enter the inputs; batching shifts links correctly.
- `tests/test_link_model.py`: one score per link; swapping a link's ends gives the same score; the model only takes real-life inputs; training repeats exactly.
- `tests/test_link_train.py`: ROC-AUC and AP on known values; the cue rule on a hand-made patient (a hit, a broken link, a lost neighbour, a skipped same-story link, a memory without a cue); the best checkpoint is restored.
- [tests/test_run_links.py](tests/test_run_links.py): the options, one full row per block, and task 2's results file keeps its own header.
- [tests/test_baselines.py](tests/test_baselines.py): the two cut points find clean groups in either direction; majority, recency and lookup fit on the training patients; label propagation keeps asked memories' tries and spreads them to unasked neighbours; removing links works on a copy; every link baseline gives each link one score.
- [tests/test_explain_truth.py](tests/test_explain_truth.py): removing no links gives the run back, and the stored starting damage spreads into the final damage; removing links leaves the simulator alone; the random control is refused; on hand-made maps, a cue link is decisive for every memory its chain carries, and a link can be decisive through the damage it carries; link distance counts from the nearest end.
- [tests/test_explain_model.py](tests/test_explain_model.py): link scores follow the two directions of each link; inputs that are 0 don't count in a group's score; only unasked memories the model gets right are picked, at most per class; links out of the model's reach score 0; the same explainer seed gives the same explanation; stability compares only links with a score.
- [tests/test_score_explanations.py](tests/test_score_explanations.py): own and neighbours' links are told apart; ties are broken at random; taking links off changes what the model sees; hit@1 and ROC-AUC on a hand-made memory; memories without a decisive link are left out; taking the decisive link off is noticed; shuffling only matters for inputs the model uses.

---

## Known limits right now

- **Age means "when it was talked about", not "when it happened".** All memories come from 8 months of chats. A memory about Calvin's childhood that he mentions in session 29 counts as new, so the simulator may damage it early. That is backwards. Only a few memories are like this (about 2–3 for Calvin). How to handle them is still an open question.
- **Important memories are almost never lost** (0–5% when old). That fits the literature for old important memories, but makes them easy to guess.
- **Only 6 newer important memories**, so the "newer important" numbers are noisy.
- **Most hard-to-reach memories are one link from an accessible one** (mean chain length 1.03–1.20). If a simple "count the links" method does as well as the graph model, that is why.
- **Only Calvin has reviewed important memories.** For other people, no memory gets extra toughness.
- **The term links are not rated by hand yet.** If the ratings come back bad, the map changes (freeze it again), and the numbers above will too.
- **Hard to reach is not the smallest group** at mild and medium, and it grows with severity. In typical Alzheimer's, hints help less than that (Teichmann et al. 2017), so our simulated patients respond to hints more than real ones, and results on hard to reach are optimistic. Kept on purpose, so there are enough hard-to-reach memories to learn from.
- **Only memories with a dataset question are ever asked about** (62 of 136). Checked: they look like the other 74 (same age, links, retold share and label mix), so this does not skew anything.
- **The task 1 models ignore link types and weights.** The task 2 model uses them.
- **Task 2 is easy by construction:** a link's state follows the damage of its two memories, which follows age. Treat its high ROC-AUC with that in mind.
- **One person:** every patient shares Calvin's map, so the models can learn "this memory is usually lost". This shows learnability on Calvin's map, not on a new person. The lookup baseline (0.644 with no features) shows how much that is worth.
- **The GCN does not beat the best baseline** (logistic regression + neighbours) at leak 0.3. Only GraphSAGE does.
- **For picking a cue, the link model alone ties logistic regression.** Its lead is in ROC-AUC and in the product with task 1.
- **Explainability is on one seed block only** (no ± yet), and only for the task 1 model. GNNExplainer needed tuning to be useful at all, can't single out the decisive link, and its input scores are unreliable; the rule-level conclusions rest on the link-removal and shuffle tests. The answer key is the simulator's own definition of a cause.

## Not built yet

| Next | What | File (planned) |
|---|---|---|
| 1 | Ablations: without the text, without the tries, without each link type | `src/run_gcn.py` |
| 2 | R-GCN (one weight per link type), and a simulator setting where some link types break more easily | `src/gcn_model.py`, `src/simulator.py` |
| 3 | Explainability on more seed blocks (only block 0 so far, so no ± yet), and for the task 2 link model | `src/run_explain.py --first-seed 1000`, … |
| 4 | Stronger rule test: switch one simulator rule off (retold toughness, spread) or on (route toughness), retrain, and check the model's use of that input follows | `src/score_explanations.py` + simulator settings |