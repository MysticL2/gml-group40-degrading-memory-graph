# Graph Machine Learning – Final Project (Group 40)

Telling lost memories from hard-to-reach ones in a degrading memory graph.

**What is built and how it works:** [IMPLEMENTATION.md](IMPLEMENTATION.md): the memory map, the damage simulator, the two models (task 1: the state of each memory; task 2: which links still work and which cue to try), their results, the baselines, the explainability study (does the model follow the simulator's rules?), and short answers to common questions. Decisions, walkthroughs and reviews are in [docs/](docs/).

**Latest results** (every model and baseline, both tasks): [outputs/report/results.md](outputs/report/results.md).

## Setup (do once)
```bash
# 1. clone the repo
git clone https://github.com/MysticL2/gml-group40-degrading-memory-graph.git
cd gml-group40-degrading-memory-graph

# 2. create and activate the environment
conda create -n gml python=3.11 -y
conda activate gml

# 3. install everything (includes the spaCy model en_core_web_trf, a 460 MB download)
pip install -r requirements.txt

# 4. download the dataset
python download_data.py
```

> Always run `conda activate gml` before working on the project.
> In VS Code / Jupyter, select the **gml** interpreter/kernel.

## Data

- **Dataset:** [LoCoMo](https://github.com/snap-research/locomo) [Maharana et al., 2024]: 10 long conversations between 2 people each, so 20 people. `download_data.py` saves it to `data/locomo10.json` (not committed).

- **Memories:** we use the `observation` field: short facts about each person, extracted from the conversation by an LLM. One fact = one memory (node). 82 to 172 per person, 2,541 in total.

- **Links:** the dataset has no graph, so we build one per person. Two memories are linked when they are:
  - **conversation:** from the same session, said within 3 lines of each other (the same few minutes of one chat) [Kahana, 1996]. In memory, things recalled close together tend to be associated: people move from one memory to a related one, so the order in which memories come up shows which are linked. Memories brought up together in a conversation are therefore likely connected.
  - **term:** about the same named entity or the same concept [Anderson, 1974]. In memory, facts that share a concept are connected through it. The more facts a concept is linked to, the slower each of them is to recall (called the "fan effect"), so common terms are ignored and rare ones count for more. Found with spaCy (`src/terms.py`):
    - An *entity* is a name: a person, place, organisation, event, title or product. "Harry Potter" is one entity. Dates, numbers, languages and nationalities are not entities, and neither are the two speakers' own names. An entity found in more than 25% of a person's memories is ignored.
    - A *concept* is a noun outside every name and date, in its dictionary form ("mugs" becomes "mug"). Very general nouns ("thing", "day") are removed. A concept must appear in at least 2 and at most 10% of a person's memories.
    - Any term found in more than 12 memories is skipped, so one term cannot link a large group.
    - A link is made when two memories share a named entity, or 2 or more terms. Sharing only one concept is enough only if the two memories are also similar in meaning (topic similarity of at least 0.4). Otherwise most term links come from one ordinary word and many are weak.
    - Each link stores the shared terms, a kind (entity, concept or both) and a weight: the sum of log(N / number of memories with the term) over the shared terms, where N is the person's number of memories [Spärck Jones, 1972].

    Why these rules and settings, and what we tried before: see [docs/DECISIONS.md](docs/DECISIONS.md).
  - **topic:** similar in meaning, measured with sentence embeddings [Reimers & Gurevych, 2019]. In memory, concepts related in meaning are connected, and thinking of one spreads activation to its neighbours, more strongly the closer they are [Collins & Loftus, 1975]. Each link therefore stores how similar the two memories are. Each memory is linked to its 3 most similar memories if they score at least 0.5. A memory with no link of any type stays in the graph on its own.

  So conversation links stay inside one chat, and topic and term links connect different chats. A pair of memories can be linked in more than one way, and the graph keeps every type on that link.

- **Route labels:** each memory is labelled verbal, emotional, sensory or musical by `qwen3:8b` (via Ollama). Music is easy for the LLM to miss, so a word check ("song", "guitar", "concert", ...) marks a memory musical first. Done for all 20 people. Saved in `outputs/labels_qwen3/<conv>_<person>.json`. The older `llama3` labels (Caroline only) are in `outputs/labels_llama3/`. **Don't regenerate them**, just `git pull`.

    **Why:** an LLM can give slightly different labels on another computer, and everyone must use the same labels.

- **Which person:** we use **Calvin** (conv-50). His memories are spread most evenly over the 4 route labels, so every route has memories to test. See [docs/DECISIONS.md](docs/DECISIONS.md).

- **Important episodes:** some memories matter more to a person than others. We find them in two ways:
  - **retold:** the person tells the same memory again in different sessions. Two memories are the same when their topic similarity is at least 0.7 and they come from different sessions (one remark is often split into several facts within one session, which is not a retelling). A memory told in 3 or more sessions is important. In memory, what is rehearsed is kept better.
  - **significant:** what happened matters, even if it is told only once: a high point, a low point or a turning point in the person's life story [McAdams, 2001], such as Calvin's car accident. `qwen3:8b` scores each memory from 1 to 5, seeing only that one memory, so it cannot count retellings and the two ways stay separate. A score of 4 or more is significant.

  Both lists are then checked by hand, and the kept memories are grouped into **episodes**: one event or theme, however many facts tell it. Without this, one event told six times (Calvin touring with Frank Ocean) would count as six important memories. Each retold group becomes one episode, and every other kept memory is its own episode unless the review joins it to another one. Each episode has one **central** memory, the one most similar to the rest; the others are **retellings**. Every episode also says why it is important: retold, significant or both.

  All retellings of one memory say the same thing, so they should decay alike: keep all of a retold group or none of it. The script warns when a review keeps only part of one.

  Done for Calvin: 29 memories in 14 episodes. Saved in `outputs/important_memories/conv-50_Calvin_episodes.json`, with a `nodes` part (memory id -> episode and role) to join with the graph.

- **Recall attempts:** the dataset has questions like "When was Calvin's concert in Tokyo?". Each one points to the memories it is about (62 of Calvin's 136 memories have at least one). We keep them as attempts to remember. Trick questions (category 5, which ask about the wrong person on purpose) and questions only about the other speaker are skipped.

    **Why:** if the model saw the damaged graph directly, it could read the answer from the links (no links left = lost, weak links = hard to reach). Instead, for each simulated patient the simulator "asks" about 27 of these 62 memories, 5 times each, and the model only sees how each try went (came back alone, only with a hint, or not at all). A failed question can mean the memory is lost or just hard to reach, and the model has to look at the neighbouring memories to tell which. That is why a graph model is needed.

## How to run
All commands are run from this repo's folder.

**1. Build one person's graph**

Calvin, the person we use (the default):
```bash
python src/one_person.py
```

Someone else, by name:
```bash
python src/one_person.py Melanie
```

Three different people are called John, so for them add the conversation:
```bash
python src/one_person.py John conv-41
```

Prints the counts and saves to `outputs/`:
- `<conv>_<person>.json`: the graph (memories, links, labels, questions). Not committed: this command makes it.
- `figures/<conv>_<person>.png`: links coloured by type
- `figures/<conv>_<person>_labels.png`: memories coloured by route label

**2. Check you have the same graph**

For Calvin you should see **136 memories, 540 links: 73 conversation, 352 term, 245 topic**.

**3. Run the tests**
```bash
python -m unittest discover tests     # 158 tests, a few seconds
```

**4. Numbers about the term links (optional)**
```bash
python analysis/term_report.py
python analysis/term_options.py
```
Both rebuild all 20 graphs (about a minute each) and write to `outputs/term_report/`, which is not committed:
- `report.md`: counts per person, overlap with the other link types, most frequent terms.
- `options_conv-50_Calvin.md`: the link rules we tried, compared on the same links.

**5. Rate the term links**

`outputs/term_report/review_links.csv` has 90 term links to rate by hand. It is committed and the scripts never overwrite it. The rating scale is in [docs/DECISIONS.md](docs/DECISIONS.md).

**6. Make labels for a new person**

Needs [Ollama](https://ollama.com) running with `qwen3:8b` (`ollama pull qwen3:8b`).
```bash
python src/label_types.py Melanie
```
Labels are done for all 20 people.

**7. Find the important episodes of a person**

Done for Calvin. For someone else, run the three steps in order (step 2 needs Ollama, like the labels):
```bash
python analysis/repeated_memories.py Melanie     # memories retold across sessions
python analysis/significance_qwen.py Melanie     # LLM significance score per memory (a few minutes)
python analysis/important_episodes.py Melanie    # first run: makes the review file and stops
```
The first run of `important_episodes.py` makes `outputs/important_memories/<conv>_<person>_review.csv`, with every memory that is retold or significant. Fill in its `keep` column (yes / no) by hand, and, to put two memories in one episode, the id of the other memory in `same_episode_as`. Then run `important_episodes.py` again. It never overwrites the review file. It saves:
- `important_memories/<conv>_<person>_episodes.json`: the episodes, their memories and why each is important
- `figures/<conv>_<person>_episodes.png`: one colour per episode, its central memory large and numbered

**8. Freeze the graph**

Done for Calvin, and committed in `outputs/frozen/conv-50_Calvin/` (`nodes.csv`, `edges.csv`, `embeddings.npy`). The models load this frozen graph, so everyone uses exactly the same map, even though spaCy and Sentence-BERT can differ slightly between machines. Freeze again only when the graph rules or the important episodes change:
```bash
python src/adapter.py                    # Calvin
python src/adapter.py Melanie conv-26    # someone else (no memory marked important)
```
In code: `from adapter import load_frozen; g = load_frozen("Calvin", "conv-50")` gives the same graph as `add_importance(load_graph("Calvin"))`.

**9. Train and evaluate the memory classifier (task 1)**

The command creates 50 simulated patients, runs each at mild, medium and severe damage, and keeps
all three versions of a patient in the same train/validation/test split. It trains with weighted
cross-entropy, selects the checkpoint by validation macro-F1 on unobserved memories, and evaluates
the selected model once on the held-out test patients. It repeats all of this for 5 seed blocks
(patients 0-49, 1000-1049, ..., 4000-4049) and prints mean ± std over the blocks, for unobserved,
observed and all memories, per severity, and the confusion matrix. The same seed gives the same
result.

```bash
python src/run_gcn.py                   # leak 0.3 (the default), about 1 minute
python src/run_gcn.py --leak 0.6        # damage spreads more strongly
python src/run_gcn.py --random-damage   # the random-damage control
python src/run_gcn.py --model sage      # GraphSAGE layers: a memory's own tries kept apart from its neighbours'
```

The default model is the GCN; GraphSAGE (`--model sage`) is the better one. Each run appends one
row per block to `results/task_a.csv` (commit this file). Checkpoints and full metrics go to
`outputs/gcn/<model>_<damage>_leak<leak>/block<seed>/` (not committed).

Both models are tuned on the validation patients with `python src/tune_gcn.py --model sage` and
`--model gcn`, 16 settings each, written to `results/tuning_task1.csv`. GraphSAGE uses hidden 128,
dropout 0.2, learning rate 3e-3 and weight decay 5e-4. The GCN uses the same but with hidden 64.

```sh
python src/run_gcn.py --model sage --hidden-dim 128 --dropout 0.2 --learning-rate 3e-3
python src/run_gcn.py --model gcn --dropout 0.2 --learning-rate 3e-3
```

**10. Train and evaluate the link scorer (task 2)**

A separate model scores how likely each healthy link still works, and for every truly hard-to-reach
memory its top-scored link is the cue to try (hit@1). The cue is ranked twice: by link score alone,
and by link score × a task 1 model's predicted chance that the other end is accessible. Both
models are also scored together, end to end: task 1 picks which memories are hard, task 2 their
cue. Same patients, seed blocks and options as step 9.

```bash
python src/run_links.py                   # leak 0.3, 5 blocks, about 3-4 minutes
python src/run_links.py --leak 0.6
python src/run_links.py --random-damage
```

Each run appends one row per block to `results/task_b.csv` (commit this file). Checkpoints go to
`outputs/links/` (not committed).

The link scorer is tuned the same way with `python src/tune_links.py`, written to
`results/tuning_task2.csv`. It uses hidden 128 and dropout 0.2.

```sh
python src/run_links.py --hidden-dim 128 --dropout 0.2
```

**11. Baselines and the report tables**

The baselines get the same patients, inputs and scores as the graph models, and the same tuning
budget of 16 settings on the validation patients.

```sh
python analysis/experiments.py tune
python analysis/experiments.py test
python analysis/experiments.py test --leak 0.6
python analysis/experiments.py test --random-damage
python analysis/experiments.py tune --links
python analysis/experiments.py test --links
python analysis/report_results.py
```

- `tune` scores every setting of the task 1 baselines on the validation patients and prints the best
  ones, which go into `SETTINGS` in `src/baselines_task1.py`.
- `test` scores the task 1 baselines on the test patients and adds them to `results/task_a.csv`.
- `--leak 0.6` and `--random-damage` do the same at the stronger leak and with random damage.
- `--links` does all of this for the task 2 baselines, written to `results/task_b.csv`.
- `report_results.py` makes the tables and figures for the report in `outputs/report/`.

**Where to see the results.** Every model and baseline side by side, mean ± std over the 5 seed
blocks on the test patients:
- [outputs/report/results.md](outputs/report/results.md): both tables in markdown, the quickest look.
- `outputs/report/memory_labels.pdf` / `.tex` (task 1) and `cue_links.pdf` / `.tex` (task 2): the
  figures and LaTeX tables for the report.
- `results/task_a.csv` and `results/task_b.csv`: the raw rows, one per (model, seed block, damage
  setting), with every score. `report_results.py` uses the latest 5 rows of each.

What the numbers mean is in "Baselines" in [IMPLEMENTATION.md](IMPLEMENTATION.md).

**12. Explainability: what the task 1 model relies on**

The simulator knows why each memory got its label (its **decisive links**: removing one changes
the label). GNNExplainer says what the task 1 GraphSAGE relies on. These commands compare the two,
and test which inputs the model uses by shuffling them. Block 0 only so far.

```sh
python analysis/decisive_links.py              # what the answer key looks like (~25 s)
python src/tune_explainer.py                   # how picky GNNExplainer is, on validation patients (~17 min)
python src/run_explain.py                      # explain 270 test memories (~13 min)
python src/score_explanations.py --sanity      # score them (~5 min)
python src/run_explain.py --leak 0.6           # the same at leak 0.6
python src/score_explanations.py --leak 0.6 --sanity
```

- `tune_explainer.py` writes `results/tuning_explainer.csv`; the chosen setting goes into
  `EDGE_SIZE` in `src/explain_model.py` (now 0.05).
- `run_explain.py` saves the explanations and the model to `outputs/explain/` (not committed).
- `score_explanations.py` prints four tables (honest?, right links?, which inputs?, sanity check)
  and appends one row per number to `results/explain.csv`. Add `--first-seed 1000` (and so on) to
  both for another seed block.

What the numbers mean is in "Explainability" in [IMPLEMENTATION.md](IMPLEMENTATION.md).

## Code overview
| File | What it does |
|---|---|
| `download_data.py` | Downloads LoCoMo into `data/` |
| `src/load_locomo.py` | Reads each person's facts and questions |
| `src/config.py` | Every setting of the graph, in one place |
| `src/build_graph.py` | Builds one person's graph (the link rules) |
| `src/terms.py` | Finds the entities and concepts of each memory and the term links |
| `src/label_types.py` | Labels memories with `qwen3:8b` (already done for all 20) |
| `src/one_person.py` | Runs everything for one person, saves the graph and two pictures |
| `src/simulator.py` | Damages a person's graph with four rules, gives each memory and link its label, makes the recall tries the model sees, and splits patients into train / val / test. How it works: [IMPLEMENTATION.md](IMPLEMENTATION.md) |
| `src/explore.py` | A web page to look at the graph and the simulator (zoom, click, change patient and severity) |
| `src/adapter.py` | Freezes a person's graph to `nodes.csv`, `edges.csv` and `embeddings.npy`, and loads it back (`load_frozen`) |
| `src/gcn_data.py` | Converts simulator runs into PyTorch Geometric graphs and creates patient-level splits |
| `src/gcn_model.py` | Task 1 models: a two-layer GCN and GraphSAGE that predict accessible, hard to reach or lost for each memory |
| `src/gcn_train.py` | Weighted training, validation, early stopping and checkpointing |
| `src/gcn_metrics.py` | Classification metrics for all, observed and unobserved memories |
| `src/run_gcn.py` | Task 1: the complete experiment (5 seed blocks, any leak, random control), written to `results/task_a.csv` |
| `src/tune_gcn.py` | Tunes the task 1 model on validation patients only |
| `src/tune_links.py` | Tunes the task 2 link scorer on validation patients only |
| `src/link_data.py` | Task 2: adds the healthy link features and the working/broken targets to each simulated patient |
| `src/link_model.py` | Task 2: the link scorer (its own GraphSAGE layers + a small network per link) |
| `src/link_train.py` | Task 2: training, ROC-AUC and AP, and the cue ranking (hit@1) |
| `src/run_links.py` | Task 2: the complete link-scorer experiment, written to `results/task_b.csv` |
| `src/baselines_task1.py` | The task 1 baselines, from the most common label up to logistic regression with the neighbours' features |
| `src/baselines_task2.py` | The task 2 baselines, from a random link up to logistic regression on the link features |
| `tests/test_terms.py` | Tests for the term links |
| `tests/test_simulator.py` | Tests for the simulator |
| `tests/test_adapter.py` | Tests that a frozen graph loads back identical, in the same order |
| `tests/test_gcn_*.py`, `tests/test_run_gcn.py`, `tests/test_tune_gcn.py` | Tests for the task 1 inputs (including leakage checks), models, training, scores, runner and tuning |
| `tests/test_link_*.py`, `tests/test_run_links.py` | Tests for the task 2 inputs, model, scores, cue ranking and runner |
| `tests/test_baselines.py` | Tests for the baselines of both tasks |
| `src/explain_truth.py` | The true explanations to score GNNExplainer against: the decisive links of every memory (removing one changes its label) |
| `tests/test_explain_truth.py` | Tests for the true explanations |
| `src/explain_model.py` | GNNExplainer on the task 1 GraphSAGE: what the model relies on, a score per link and per input |
| `src/run_explain.py` | Explains unasked test memories of one seed block, saved to `outputs/explain/` (not committed) |
| `tests/test_explain_model.py` | Tests for the GNNExplainer step |
| `src/tune_explainer.py` | Chooses how picky GNNExplainer is (`edge_size`) on validation patients, by how much the model needs the links it picks, written to `results/tuning_explainer.csv` |
| `src/score_explanations.py` | Scores the explanations: are they honest, do they find the decisive links, which inputs the model really uses, and a sanity check, written to `results/explain.csv` |
| `tests/test_score_explanations.py` | Tests for scoring the explanations |
| `analysis/term_report.py` | Numbers about the term links for all 20 people. Changes nothing in the graph |
| `analysis/term_options.py` | Compares the link rules we tried, for one person. Changes nothing in the graph |
| `analysis/label_spread.py` | How evenly each person's memories are spread over the 4 route labels |
| `analysis/repeated_memories.py` | Finds the memories a person retells across sessions. Changes nothing in the graph |
| `analysis/significance_qwen.py` | Scores how significant each memory is with `qwen3:8b`. Changes nothing in the graph |
| `analysis/important_episodes.py` | Groups the hand-checked important memories into episodes. Changes nothing in the graph |
| `analysis/damage_pictures.py` | Pictures of Calvin's graph when healthy and after each severity of damage. Changes nothing in the graph |
| `analysis/damage_stats.py` | Prints what the simulator does to Calvin's graph as a table. Changes nothing in the graph |
| `analysis/decisive_links.py` | Prints how many memories have decisive links, how many, and how far away, per severity and leak. Changes nothing in the graph |
| `analysis/compare_settings.py` | Checks that simulator settings keep the order from the literature (old important < old normal < newer important < newer normal memories lost) |
| `analysis/experiments.py` | Tunes the baselines of both tasks on the validation patients and tests them like `run_gcn.py` and `run_links.py`, written to `results/` |
| `analysis/report_results.py` | Makes the result tables and figures for the report in `outputs/report/` |
| `outputs/frozen/conv-50_Calvin/` | Calvin's frozen graph (`nodes.csv`, `edges.csv`, `embeddings.npy`), what the models load |
| `results/task_a.csv`, `results/task_b.csv` | One row per (model, seed block, setting) for task 1 and task 2 |
| `results/tuning_*.csv` | One row per (setting, seed block) of every tuning run, scored on validation patients |
| `results/explain.csv` | One row per explainability number (part, measure, ranking, value), per leak, seed block and GNNExplainer setting |
| `outputs/report/` | The result tables (`.tex`) and figures (`.pdf`) for the report, and both tables in markdown |
| `IMPLEMENTATION.md` | What is built so far and how it works, with the latest results |
| `docs/DECISIONS.md` | What we decided and what is still open |
| `docs/CODE_WALKTHROUGH.md` | Every data and simulator file, function by function (26 Oct) |
| `docs/MODEL_WALKTHROUGH.md`, `docs/MODEL_REVIEW.md` | The model review of 30 Oct and its walkthrough (before the fixes) |

## Troubleshooting
- **Warnings about symlinks or `HF_TOKEN`** (Windows): harmless, ignore them.
- **`Connection refused`** when labelling: Ollama isn't running. Open the Ollama app, or run `ollama serve` in another terminal.
- **`An Application Control policy has blocked this file`** (Windows): Smart App Control is blocking `pyarrow`. Turn it off in Windows security -> App & browser control -> Smart App Control.

## Known limitations so far
- All data is synthetic (conversations and facts were made by LLMs).
- The link settings in `src/config.py` were picked by looking at the results, not tested. Other values would give a different graph. Ideally we should tune them.
- Some memories have no links. This is fine: the model still sees their text and answers.
- Most term links come from ordinary nouns, not names, and we have not checked by hand whether they are good. This and the other open questions are in [docs/DECISIONS.md](docs/DECISIONS.md).
- Labels are not hand checked yet. Emotional vs. verbal is the least reliable.
- Music is rare for most people (0 to 6 musical memories). Four people have many: Calvin 52, Jon 45, Dave 25, Gina 24. For Calvin, 49 of the 52 come from the word check, not the LLM.
- Even for Calvin, emotional (11) and sensory (8) memories are few.
- The settings for important episodes (similarity 0.7, 3 sessions, score 4) were picked by looking at Calvin only. For Calvin most important episodes are about music, so importance and the musical label overlap.
- The limits of the simulator and the models (one person, an optimistic hard-to-reach class, a task 2 that is partly easy by construction) are in "Known limits right now" in [IMPLEMENTATION.md](IMPLEMENTATION.md).

## References
- Anderson, J. R. (1974). Retrieval of propositional information from long-term memory. *Cognitive Psychology*, 6(4), 451–474.
- Collins, A. M., & Loftus, E. F. (1975). A spreading-activation theory of semantic processing. *Psychological Review*, 82(6), 407–428.
- Kahana, M. J. (1996). Associative retrieval processes in free recall. *Memory & Cognition*, 24(1), 103–109.
- Maharana, A., Lee, D.-H., Tulyakov, S., Bansal, M., Barbieri, F., & Fang, Y. (2024). Evaluating very long-term conversational memory of LLM agents. *ACL 2024*.
- McAdams, D. P. (2001). The psychology of life stories. *Review of General Psychology*, 5(2), 100–122.
- Reimers, N., & Gurevych, I. (2019). Sentence-BERT: Sentence embeddings using Siamese BERT-networks. *EMNLP-IJCNLP 2019*.
- Spärck Jones, K. (1972). A statistical interpretation of term specificity and its application in retrieval. *Journal of Documentation*, 28(1), 11–21.
