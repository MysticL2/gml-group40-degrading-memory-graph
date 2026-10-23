# Graph transformer (GraphGPS)

What the graph transformer does, why, how to run it, and what it scores on Calvin. It uses Jasraj's simulator (`src/simulate.py`, version 0). The graph is described in [README.md](README.md), and the simulator in [IMPLEMENTATION.md](IMPLEMENTATION.md).

Based on Rampášek et al. (2022), *Recipe for a General, Powerful, Scalable Graph Transformer*, NeurIPS ([arXiv 2205.12454](https://arxiv.org/abs/2205.12454)).

Last updated: 23 October 2026.

---

## The two tasks

For each of Calvin's 136 memories in a simulated patient:

1. **Task 1:** is it accessible, hard to reach or lost?
2. **Task 2:** which of the 540 healthy links broke? From that, which cue should a carer try?

The model sees the **healthy** map and the answer counts of the 27 revealed memories (1 in 5). It never sees the damage.

## The model in one page

A GraphGPS layer runs two things side by side on the same memory states and adds the results:

| Part | What it does | Why we need it |
|---|---|---|
| **Message passing (GINE)** | each memory collects messages from its linked memories, using the link types and weights | damage spreads one step along links |
| **Attention** | each memory looks at **every** other memory | answers are few (27 per patient), and a memory can be far from any revealed one |
| **Random-walk encoding (RWSE)** | numbers that describe how tightly a memory is woven into the map | attention alone ignores the links |

### The maths

Memory states $X^{\ell} \in \mathbb{R}^{136 \times d}$, link features $E$, healthy adjacency $A$:

$$
X^{\ell+1} = \mathrm{MLP}\big(\underbrace{\mathrm{Norm}(\mathrm{GINE}(X^{\ell}, E, A) + X^{\ell})}_{\text{local}} + \underbrace{\mathrm{Norm}(\mathrm{Attn}(X^{\ell}) + X^{\ell})}_{\text{global}}\big)
$$

**Message passing (GINE):**
$$
h_i \leftarrow \mathrm{MLP}\Big((1+\epsilon)h_i + \sum_{j \in \mathcal{N}(i)} \mathrm{ReLU}(h_j + W_e e_{ij})\Big)
$$

**Attention:**
$$
h_i \leftarrow \sum_{j=1}^{136} \mathrm{softmax}_j\Big(\tfrac{(W_Q h_i)^\top W_K h_j}{\sqrt{d_k}}\Big) W_V h_j
$$

There are only 136 memories, so full attention is cheap (136² ≈ 18,500 pairs). We skip the paper's faster attention variants.

**Random-walk encoding.** With $P = D^{-1}A$:
$$
\mathrm{RWSE}_i = \big[P_{ii}, (P^2)_{ii}, \dots, (P^{16})_{ii}\big]
$$
This is the chance that a random walk from memory $i$ is back at $i$ after $k$ steps. A memory in a tight cluster returns often; one on a chain or bridge rarely does. That is close to "how many routes lead back to this memory", which is what separates hard to reach from lost.

**Why RWSE and not the Laplacian eigenvectors (LapPE)?**
1. **RWSE is uniquely defined.** Eigenvectors have arbitrary signs, and repeated eigenvalues make them arbitrary up to rotation.
2. **Calvin's graph has 3 pieces** (134 memories plus 2 unlinked ones). That repeats eigenvalue 0, and the matching eigenvectors only say which piece a memory is in.
3. **LapPE coordinates act like a memory ID.** Every patient uses the same map, so the model could memorise individual memories.
4. **RWSE measures route redundancy.**

LapPE is a planned comparison, not tested yet.

### Inputs

| | Size | What |
|---|---|---|
| Memory features (same in every patient) | 43 | text embedding (PCA to 32), route label (4), session, session of first telling, position in session, mentions, is retold, has a question, no links |
| Link features | 8 | conversation / term / topic, term weight, topic similarity, term kind (entity / concept / both) |
| Answers (per patient) | 2 | $[r_i,\ r_i \cdot a_i/5]$ with $r_i$ = revealed. The flag keeps "not asked" apart from "asked, 0 of 5". |

### Outputs and loss

- **Task 1:** $\hat y_i = \mathrm{softmax}(\mathrm{MLP}(h_i))$ over the 3 labels. Class-weighted cross-entropy.
- **Task 2:** for each healthy link, $\hat z_{ij} = \sigma(\mathrm{MLP}[h_i \odot h_j,\ |h_i - h_j|,\ e_{ij}])$ = P(link broken). Symmetric in $i, j$. Binary cross-entropy.
- **Loss:** $\mathcal{L} = \mathcal{L}_{\text{memory}} + 0.5\,\mathcal{L}_{\text{link}}$.
- **Cue to try** for a memory called hard to reach: the link $(v, c)$, from the memory or one of its retellings $v$ to a memory $c$ outside the story, with the highest
  $$(1 - P(\text{link broken})) \cdot P(c \text{ accessible})$$
- *Is this link prediction?* It is classification of **existing** links (which ones are gone), like removed-edge prediction. It does not find new links.

### Settings

- **Model:** 4 layers, width 64, 4 attention heads, dropout 0.2, attention dropout 0.3, 203,668 parameters.
- **Training:** AdamW, lr 1e-3, 5 warm-up epochs then cosine over 60 epochs; we keep the epoch with the best validation score.
- All settings are in `src/config.py` (`GT_*`).

## Data and splits

- **Patients:** 500 simulated patients on Calvin's map, split by patient: 300 train, 100 validation, 100 test (`split_seeds`). Each patient has its own damage and its own 27 revealed memories.
- **Over 500 patients:**
  - 43% accessible, 28% hard to reach, 29% lost
  - 65% of links broken
  - about 8 memories per patient cut off
- **Choosing settings:** only on validation patients. We tried 5 settings: default, lr 3e-4, width 128 with 2 layers, dropout 0.1, link-loss weight 0.5.
  - **Rule:** the highest validation macro-F1 on unrevealed memories; within 0.003 of the best, the higher validation link AUROC, then fewer parameters.
  - Width 128 with 2 layers had the highest score (0.7106). Link-loss weight 0.5 (0.7083) was within 0.003 and had the higher AUROC (0.8517 vs 0.8501), so it was chosen.
  - All 5 settings fall within 0.007 of each other, about the same as the spread between training seeds, so the choice barely matters.
  - Test patients were used only for the final table.

## Results (100 test patients)

Main number: **macro-F1 on unrevealed memories**. Revealed memories are almost solved by counting answers. GPS is the mean ± std over 3 training seeds; the rules don't depend on a seed.

| | Most common | Session rule | Recall-only Bayes | **One-hop rule** | **GPS** |
|---|---|---|---|---|---|
| Macro-F1, unrevealed | 0.200 | 0.543 | 0.543 | 0.677 | **0.713 ± 0.003** |
| Macro-F1, revealed | 0.205 | 0.558 | 0.889 | 0.681 | **0.919 ± 0.000** |
| Macro-F1, all | 0.201 | 0.546 | 0.641 | 0.678 | **0.753 ± 0.003** |
| F1 accessible (unrevealed) | 0.599 | 0.779 | 0.779 | 0.614 | 0.723 ± 0.006 |
| F1 hard to reach (unrevealed) | 0 | 0 | 0 | 0.568 | 0.564 ± 0.016 |
| F1 lost (unrevealed) | 0 | 0.851 | 0.851 | 0.851 | 0.852 ± 0.000 |
| Hard to reach found, 1 step away | 0 | 0 | 0 | 0.807 | 0.655 ± 0.045 |
| Hard to reach found, 2 steps | 0 | 0 | 0 | 0.588 | 0.525 ± 0.016 |
| Hard to reach found, 3+ steps | 0 | 0 | 0 | 0.580 | 0.500 ± 0.016 |
| Cut-off memories called lost | 0 | 0.587 | 0.587 | 0.587 | **0.651 ± 0.001** |
| Broken links: AUROC | 0.500 | 0.765 | 0.805 | 0.788 | **0.850 ± 0.001** |
| Broken links: average precision | 0.643 | 0.818 | 0.852 | 0.828 | **0.908 ± 0.000** |
| Valid cue, given the true hard-to-reach memories (a random link: 0.167) | | | | 0.313 | **0.339 ± 0.003** |
| Valid cue, end to end | | | | **0.234** | 0.217 ± 0.011 |
| ... of which: share of true hard-to-reach memories that get a cue | | | | **0.767** | 0.672 ± 0.031 |
| ... of which: valid when a cue is given | | | | 0.305 | **0.324 ± 0.005** |

**The rules:**
- **Most common:** says accessible for every memory.
- **Session rule:** the newest third (as the simulator picks its seeds) is lost, the rest accessible.
- **Recall-only Bayes:** uses the answers and the session rule's prior, no links. On unrevealed memories it has only the prior, so it gives exactly the session rule's answers there (same 0.543). This is expected, not a bug.
- **One-hop rule:** newest third → lost; linked to the newest third → hard to reach; the rest → accessible. Its cue is a neighbour outside the newest third and not next to it.

**Valid cue:** the cue's link still works, and the cue is one step closer to an accessible memory on some shortest chain of working links. "Given the true hard-to-reach memories" asks for a cue for every truly hard memory, which scores the cue apart from Task 1. "End to end" only gives cues to memories the model itself calls hard to reach.

## What this means

1. **GPS beats every rule on both tasks:** +0.036 macro-F1 on unrevealed memories over the one-hop rule, and +0.06 link AUROC. Over the plan's three rules the gain is +0.17. The one-hop rule is the fair comparison, because the other three never predict hard to reach.
2. **Where the gain comes from:**
   - **Accessible memories next to damage:** GPS tells more of them apart from hard ones (F1 0.723 vs 0.614).
   - **Cut-off memories:** it calls more of them lost (0.651 vs 0.587).
   - **Not from hard-to-reach memories 2+ steps away:** there it finds *fewer* than the one-hop rule, which simply calls every memory next to damage hard to reach.
   
   So we have **no evidence yet that attention's long-range view helps here**. Version 0 of the simulator spreads damage one step only, and 82% of hard-to-reach memories are 1 step from an accessible one.
3. **The ceiling is low.** In the training patients, a memory linked to the newest third is accessible 50% of the time, hard to reach 45% and lost 5%. Unless it is revealed, nothing a carer can see tells these apart. That is why GPS over-predicts hard to reach (1,564 of 4,662 accessible unrevealed memories, seed 0).
4. **The cue is a modest gain.**
   - **Given the true hard-to-reach memories:** GPS picks a valid cue 33.9% of the time, against 31.3% for the cue rule and 16.7% for a random link. 65% of links are broken, so many memories have few valid cues.
   - **End to end it is slightly below the rule (0.217 vs 0.234), and the whole gap is coverage.** When GPS gives a cue, it is valid more often (0.324 vs 0.305), but it gives cues to fewer of the truly hard memories (67% vs 77%).
   - **Why coverage is capped:** about 24% of hard-to-reach memories are damage seeds that stayed weak. Without an answer, they look exactly like erased seeds, so every model calls them lost. No model that calls seeds lost can cover more than about 76%.
   - **What the end-to-end score misses:** it does not penalise cues given to memories that aren't hard to reach. The one-hop rule calls 5,240 unrevealed memories hard (45% correct); GPS calls 3,500–4,100 hard (about 51% correct).
5. **No leakage found.**
   - With labels shuffled, GPS drops to chance (macro-F1 0.341, link AUROC 0.516).
   - Inputs are identical across patients except the masked answers.
   - The cue score matched a brute-force check on 16,424 of 16,424 candidate links.
   - Runs repeat exactly with the same seed.
   - The "learns at all" check (≥ 95% on one patient) was run on a synthetic patient. One real Calvin patient also reached 99%.

## Caveats

- **Synthetic, one person:** the patients are simulated, and all of them share Calvin's map. The test checks new damage on a known map, not a new person.
- **The model can memorise memories:** memory features are identical in every patient, so it can learn per-memory odds ("memory 87 is usually damaged"). That is allowed in this split, but it would not carry over to a new person.
- **Simulator version 0:** no tougher memories yet (rule 2), and one-step spreading. Results will change when the simulator does. Every results file stores the simulator's sha256 (`5d06ba6e3c80`) and its commit, which is empty until `simulate.py` is committed.
- **The session rule is strong** because the simulator always damages the newest third. The random-damage control (`seeds_by="random"`) is not run yet.

## How to run

```bash
gml/bin/pip install torch_geometric          # once
HF_HUB_OFFLINE=1 gml/bin/python -W ignore -m unittest discover tests
HF_HUB_OFFLINE=1 gml/bin/python -W ignore src/run.py --model gps --seed 0 --set edge_loss_weight=0.5 --tag final
HF_HUB_OFFLINE=1 gml/bin/python -W ignore src/run.py --model neighbour --seed 0     # or common / session / bayes
HF_HUB_OFFLINE=1 gml/bin/python -W ignore src/run.py --summary
```

- One GPS run takes about 2 minutes on a laptop CPU.
- Run it in the foreground: on a Mac, runs left in the background were throttled to 30–60 minutes.
- Results go to `outputs/results/<model>[_<tag>]_seed<k>.json`. Round-1 results, with the old cue score, are in `outputs/results/round1/`.
- The healthy map is cached in `outputs/graphs/` (not committed).

## Code

| File | What |
|---|---|
| `src/features.py` | healthy map → PyTorch Geometric tensors; memory and link features; RWSE; one patient's labels and masked answers |
| `src/gps.py` | the GPS model, training (`train_gps`), `predict`, `predict_cue` |
| `src/baselines.py` | the four rules and the cue rule |
| `src/evaluate.py` | all scores in the table above |
| `src/run.py` | runs one model and saves its scores; `--summary` prints the table |
| `tests/test_features.py`, `tests/test_gps.py`, `tests/test_baselines.py` | including the leakage checks |

## Next

All to be agreed with the team:

- **Ablations:** no attention, no message passing, no RWSE, LapPE, no link features, a "retold" link type.
- **Controls:** random-damage control, varied simulator settings per patient.
- **When the simulator spreads further:** rerun, and check whether attention starts to help at 2+ steps.
- **Explainability:** attention maps and GNNExplainer.
- **Generalisation:** train on other people, test on Calvin.
