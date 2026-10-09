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

# 3. install everything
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
  - **entity:** about the same name or place [Anderson, 1974]. In memory, facts that share a concept (a person or a place) are connected through it. A name that appears in more than a quarter of a person's memories is ignored: the more facts a concept is linked to, the slower each of them is to recall (called the "fan effect"), so it would add many links that mean little.
  - **topic:** similar in meaning, measured with sentence embeddings [Reimers & Gurevych, 2019]. In memory, concepts related in meaning are connected, and thinking of one spreads activation to its neighbours, more strongly the closer they are [Collins & Loftus, 1975]. Each link therefore stores how similar the two memories are. Each memory is linked to its 3 most similar memories if they score at least 0.5, and always to its single most similar one, so no memory is left without links.

  So conversation links stay inside one chat, and topic and entity links connect different chats.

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

For Caroline you should see **102 memories, 229 links, 186 topic links**.

**3. Make labels for a new person**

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
| `src/build_graph.py` | Builds one person's graph (link rules and settings at the top) |
| `src/label_types.py` | Labels memories with `llama3` (already done for Caroline) |
| `src/one_person.py` | Runs everything for one person, saves the graph and two pictures |

## Troubleshooting
- **Warnings about symlinks or `HF_TOKEN`** (Windows): harmless, ignore them.
- **`Connection refused`** when labelling: Ollama isn't running. Open the Ollama app, or run `ollama serve` in another terminal.
- **`An Application Control policy has blocked this file`** (Windows): Smart App Control is blocking `pyarrow`. Turn it off in Windows security -> App & browser control -> Smart App Control.

## Known limitations so far
- All data is synthetic (conversations and facts were made by LLMs).
- The link settings (at the top of `src/build_graph.py`: 3 lines, top 3, similarity 0.5) were picked by looking at the results, not tested. Other values would give a different graph. Ideally we should tune them.
- Every memory is linked to its most similar memory, even when they are only loosely related. For Caroline, 14 of 186 topic links score below 0.5.
- Caroline's graph is one connected piece, but other people's graphs could still have small separate groups.
- The entity rule finds very few links (3 for Caroline).
- Labels are not hand checked yet. Emotional vs. verbal is the least reliable.
- Music is rare. Most people have 0 to 5 musical memories.

## References
- Anderson, J. R. (1974). Retrieval of propositional information from long-term memory. *Cognitive Psychology*, 6(4), 451–474.
- Collins, A. M., & Loftus, E. F. (1975). A spreading-activation theory of semantic processing. *Psychological Review*, 82(6), 407–428.
- Kahana, M. J. (1996). Associative retrieval processes in free recall. *Memory & Cognition*, 24(1), 103–109.
- Maharana, A., Lee, D.-H., Tulyakov, S., Bansal, M., Barbieri, F., & Fang, Y. (2024). Evaluating very long-term conversational memory of LLM agents. *ACL 2024*.
- Reimers, N., & Gurevych, I. (2019). Sentence-BERT: Sentence embeddings using Siamese BERT-networks. *EMNLP-IJCNLP 2019*.