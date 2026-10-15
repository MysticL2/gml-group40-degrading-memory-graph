# Graph Machine Learning – Final Project (Group 40)

Telling lost memories from hard-to-reach ones in a degrading memory graph.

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

    Why these rules and settings, and what we tried before: see [DECISIONS.md](DECISIONS.md).
  - **topic:** similar in meaning, measured with sentence embeddings [Reimers & Gurevych, 2019]. In memory, concepts related in meaning are connected, and thinking of one spreads activation to its neighbours, more strongly the closer they are [Collins & Loftus, 1975]. Each link therefore stores how similar the two memories are. Each memory is linked to its 3 most similar memories if they score at least 0.5. A memory with no link of any type stays in the graph on its own.

  So conversation links stay inside one chat, and topic and term links connect different chats. A pair of memories can be linked in more than one way, and the graph keeps every type on that link.

- **Route labels:** each memory is labelled verbal, emotional, sensory or musical by `qwen3:8b` (via Ollama). Music is easy for the LLM to miss, so a word check ("song", "guitar", "concert", ...) marks a memory musical first. Done for all 20 people. Saved in `outputs/labels_qwen3/<conv>_<person>.json`. The older `llama3` labels (Caroline only) are in `outputs/labels_llama3/`. **Don't regenerate them**, just `git pull`.

    **Why:** an LLM can give slightly different labels on another computer, and everyone must use the same labels.

- **Which person:** we use **Calvin** (conv-50). His memories are spread most evenly over the 4 route labels, so every route has memories to test. See [DECISIONS.md](DECISIONS.md).

- **Recall attempts:** the dataset has questions like "When was Calvin's concert in Tokyo?". Each one points to the memories it is about (62 of Calvin's 136 memories have at least one). We keep them as attempts to remember. Trick questions (category 5, which ask about the wrong person on purpose) and questions only about the other speaker are skipped.

    **Why:** if the model saw the damaged graph directly, it could read the answer from the links (no links left = lost, weak links = hard to reach). Instead, the simulator "asks" these questions on the damaged graph, and the model only sees which ones were answered. A failed question can mean the memory is lost or just hard to reach, and the model has to look at the neighbouring memories to tell which. That is why a graph model is needed.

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
python -m unittest discover tests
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

`outputs/term_report/review_links.csv` has 90 term links to rate by hand. It is committed and the scripts never overwrite it. The rating scale is in [DECISIONS.md](DECISIONS.md).

**6. Make labels for a new person**

Needs [Ollama](https://ollama.com) running with `qwen3:8b` (`ollama pull qwen3:8b`).
```bash
python src/label_types.py Melanie
```
Labels are done for all 20 people.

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
| `tests/test_terms.py` | Tests for the term links |
| `analysis/term_report.py` | Numbers about the term links for all 20 people. Changes nothing in the graph |
| `analysis/term_options.py` | Compares the link rules we tried, for one person. Changes nothing in the graph |
| `analysis/label_spread.py` | How evenly each person's memories are spread over the 4 route labels |
| `DECISIONS.md` | What we decided and what is still open |

## Troubleshooting
- **Warnings about symlinks or `HF_TOKEN`** (Windows): harmless, ignore them.
- **`Connection refused`** when labelling: Ollama isn't running. Open the Ollama app, or run `ollama serve` in another terminal.
- **`An Application Control policy has blocked this file`** (Windows): Smart App Control is blocking `pyarrow`. Turn it off in Windows security -> App & browser control -> Smart App Control.

## Known limitations so far
- All data is synthetic (conversations and facts were made by LLMs).
- The link settings in `src/config.py` were picked by looking at the results, not tested. Other values would give a different graph. Ideally we should tune them.
- Some memories have no links. This is fine: the model still sees their text and answers.
- Most term links come from ordinary nouns, not names, and we have not checked by hand whether they are good. This and the other open questions are in [DECISIONS.md](DECISIONS.md).
- Labels are not hand checked yet. Emotional vs. verbal is the least reliable.
- Music is rare for most people (0 to 6 musical memories). Four people have many: Calvin 52, Jon 45, Dave 25, Gina 24. For Calvin, 49 of the 52 come from the word check, not the LLM.
- Even for Calvin, emotional (11) and sensory (8) memories are few.

## References
- Anderson, J. R. (1974). Retrieval of propositional information from long-term memory. *Cognitive Psychology*, 6(4), 451–474.
- Collins, A. M., & Loftus, E. F. (1975). A spreading-activation theory of semantic processing. *Psychological Review*, 82(6), 407–428.
- Kahana, M. J. (1996). Associative retrieval processes in free recall. *Memory & Cognition*, 24(1), 103–109.
- Maharana, A., Lee, D.-H., Tulyakov, S., Bansal, M., Barbieri, F., & Fang, Y. (2024). Evaluating very long-term conversational memory of LLM agents. *ACL 2024*.
- Reimers, N., & Gurevych, I. (2019). Sentence-BERT: Sentence embeddings using Siamese BERT-networks. *EMNLP-IJCNLP 2019*.
- Spärck Jones, K. (1972). A statistical interpretation of term specificity and its application in retrieval. *Journal of Documentation*, 28(1), 11–21.