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
    - A link is made when two memories share a named entity, or 2 or more terms. Sharing only one concept is enough only if the two memories are also similar in meaning (topic similarity of at least 0.4). Without this, most term links came from one ordinary word and many were weak: a photo of a yoga pose was linked to a photo of someone's mother. The value 0.4 has to stay below the topic threshold of 0.5, otherwise the rule mostly repeats the topic links. `outputs/term_report/options_conv-26_Caroline.md` compares this rule with the others we tried.
    - Each link stores the shared terms, a kind (entity, concept or both) and a weight: the sum of log(N / number of memories with the term) over the shared terms, where N is the person's number of memories [Spärck Jones, 1972].

    This replaces the earlier rule that matched capitalised words, which treated "Friday" and "Japanese" as names and split "Harry Potter" in two. `outputs/term_report/report.md` compares the two.
  - **topic:** similar in meaning, measured with sentence embeddings [Reimers & Gurevych, 2019]. In memory, concepts related in meaning are connected, and thinking of one spreads activation to its neighbours, more strongly the closer they are [Collins & Loftus, 1975]. Each link therefore stores how similar the two memories are. Each memory is linked to its 3 most similar memories if they score at least 0.5, and always to its single most similar one, so no memory is left without links.

  So conversation links stay inside one chat, and topic and term links connect different chats. A pair of memories can be linked in more than one way, and the graph keeps every type on that link.

- **Route labels:** each memory is labelled verbal, emotional, sensory or musical by `llama3` (via Ollama). Saved in `outputs/labels_<conv>_<person>.json`. **Don't regenerate them**, just `git pull`.

    **Why:** an LLM can give slightly different labels on another computer, and everyone must use the same labels.

- **Recall attempts:** the dataset has questions like "When did Caroline go to the support group?". Each one points to the memories it is about (58 of Caroline's 102 memories have at least one). We keep them as attempts to remember.

    **Why:** if the model saw the damaged graph directly, it could read the answer from the links (no links left = lost, weak links = hard to reach). Instead, the simulator "asks" these questions on the damaged graph, and the model only sees which ones were answered. A failed question can mean the memory is lost or just hard to reach, and the model has to look at the neighbouring memories to tell which. That is why a graph model is needed.

## How to run
All commands are run from this repo's folder.

**1. Build one person's graph**

Caroline (the default):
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
- `<conv>_<person>.png`: links coloured by type
- `<conv>_<person>_labels.png`: memories coloured by route label

**2. Check you have the same graph**

For Caroline you should see **102 memories, 391 links: 60 conversation, 270 term, 186 topic**.

**3. Term report and tests**
```bash
python src/term_report.py
python -m unittest discover tests
```
The report rebuilds all 20 graphs (about a minute) and writes `outputs/term_report/`: `report.md`, `review_links.csv` (90 links for manual review) and Caroline's graph with term links. Running it again gives identical files.

**4. Make labels for a new person**

Needs [Ollama](https://ollama.com) running with `llama3` (`ollama pull llama3`).
```bash
python src/label_types.py Melanie
```
Labels are done for: Caroline.

## Code overview
| File | What it does |
|---|---|
| `download_data.py` | Downloads LoCoMo into `data/` |
| `src/load_locomo.py` | Reads each person's facts and questions |
| `src/config.py` | Every setting of the graph, in one place |
| `src/build_graph.py` | Builds one person's graph (the link rules) |
| `src/terms.py` | Finds the entities and concepts of each memory and the term links |
| `src/label_types.py` | Labels memories with `llama3` (already done for Caroline) |
| `src/one_person.py` | Runs everything for one person, saves the graph and two pictures |
| `src/term_report.py` | Compares the term links with the old entity rule, for all 20 people |
| `src/term_options.py` | Tries ways to make the term links fewer and stronger, for one person. Changes nothing in the graph |
| `tests/test_terms.py` | Tests for the term links |

## Troubleshooting
- **Warnings about symlinks or `HF_TOKEN`** (Windows): harmless, ignore them.
- **`Connection refused`** when labelling: Ollama isn't running. Open the Ollama app, or run `ollama serve` in another terminal.
- **`An Application Control policy has blocked this file`** (Windows): Smart App Control is blocking `pyarrow`. Turn it off in Windows security -> App & browser control -> Smart App Control.

## Known limitations so far
- All data is synthetic (conversations and facts were made by LLMs).
- The link settings (in `src/config.py`: 3 lines, top 3, similarity 0.5, and the term settings 25%, 10%, 12 and similarity 0.4) were picked by looking at the results, not tested. Other values would give a different graph. Ideally we should tune them.
- Every memory is linked to its most similar memory, even when they are only loosely related. For Caroline, 14 of 186 topic links score below 0.5.
- Caroline's graph is one connected piece, but other people's graphs could still have small separate groups.
- Term links are the most common link type (4,648 over all 20 people, against 4,309 topic links), and 91% of them come from concepts, not entities. 39% connect a pair that also has a topic link. Whether the rest are real associations is not checked yet: `outputs/term_report/review_links.csv` is there for two people to rate (0, 1 or 2).
- Term links through one shared concept use the same similarity as the topic links, so the two link types are not fully independent.
- 22% of memories have no term link. They still have topic and conversation links.
- The limit of 12 memories per term also removes the largest real entities ("Harry Potter" for Tim, "Boston" for Calvin, both in 14 memories).
- Labels are not hand checked yet. Emotional vs. verbal is the least reliable.
- Music is rare. Most people have 0 to 5 musical memories.

## References
- Anderson, J. R. (1974). Retrieval of propositional information from long-term memory. *Cognitive Psychology*, 6(4), 451–474.
- Collins, A. M., & Loftus, E. F. (1975). A spreading-activation theory of semantic processing. *Psychological Review*, 82(6), 407–428.
- Kahana, M. J. (1996). Associative retrieval processes in free recall. *Memory & Cognition*, 24(1), 103–109.
- Maharana, A., Lee, D.-H., Tulyakov, S., Bansal, M., Barbieri, F., & Fang, Y. (2024). Evaluating very long-term conversational memory of LLM agents. *ACL 2024*.
- Reimers, N., & Gurevych, I. (2019). Sentence-BERT: Sentence embeddings using Siamese BERT-networks. *EMNLP-IJCNLP 2019*.
- Spärck Jones, K. (1972). A statistical interpretation of term specificity and its application in retrieval. *Journal of Documentation*, 28(1), 11–21.