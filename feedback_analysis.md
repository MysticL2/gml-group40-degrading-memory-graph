# Feedback Analysis — Checked Against the Actual Data

Verified using `locomo10.json` (10 conversations, 20 speakers, 2,541 facts total — see `data_summary.md`).

## 1. Circularity: labels defined by the same thing the model sees — **Real problem, highest priority**

Reviewer's concern: if `lost` = "most edges removed" and `hard-to-reach` = "edges remain but weak," and the model is shown edge weights/degree at test time, it isn't learning about memory — it's inverting your own damage function.

**Verdict: confirmed, not addressable by the data — this is a design problem.** Nothing in `locomo10.json` can fix this; it depends entirely on what you choose to feed the model at test time. Right now the proposal doesn't specify this, so the reviewer is right to flag it as central rather than a minor risk.

**Fix direction (as reviewer suggests):** at test time, hide raw edge strength/degree and only give the model something indirect — e.g. partial retrieval attempts (a few successful/failed cue traversals), text content, or "surviving neighbor identity" without weight. The label should not be a deterministic function of the exact fields the model sees.

## 2. Is realistic damage "easier" than random by construction? — **Real risk, worth a control**

If ordered/realistic damage removes structured clusters of edges (e.g., all verbal edges first), the resulting degree distribution will look systematically different from random damage of the same size — and a model could exploit *that pattern* rather than anything about "realism" of memory decay. This is a legitimate concern given how little edge-type diversity we'll actually have (see point 4) — with only ~3-4 edge types, "realistic" damage is close to "remove edges grouped by one categorical attribute," which is an easy signal to pick up on structurally, independent of whether the ordering is cognitively realistic.

**Verdict: confirmed as a real risk.** Needs a clearly designed control condition (e.g., random damage matched not just in quantity but in the same per-type removal counts, so order is the only varying factor).

## 3. How are the two tasks (link prediction + node classification) connected? — **Valid, and the proposal is currently silent on this**

Reviewer's suggested framing (predicting removed/weakened links = "which memories to reconnect") is the natural one and matches the caregiver use case stated in the intro. Currently the writeup doesn't specify whether link prediction runs on the clean graph or the damaged one. This is just a writing gap, not a data problem — it's cheap to fix by stating link prediction operates on the damaged graph, predicting which removed/weakened edges should be restored.

## 4. Edge types (verbal/emotional/sensory/musical) don't exist in the data — **Confirmed, you must assign them yourselves**

Checked directly: `locomo10.json` has no edge structure at all between facts/events — only:
- sequential dialogue turns (`dia_id`, in session order)
- facts/observations tied to a single `dia_id`
- QA `evidence` fields, which sometimes reference **multiple** `dia_id`s (427 of 1,986 QA pairs span 2+ dia_ids — see distribution below)

```
QA evidence length distribution (# dia_ids referenced -> count of QA pairs):
1: 1559   2: 239   3: 83   4: 58   5: 20   6: 6   7: 7   8: 2   9: 2   10: 2   11: 2   17: 1   19: 1
```

So the dataset gives you **causal/temporal links via session order**, and a weak, indirect signal of "these two facts are related" via multi-evidence QA — but **nothing resembling verbal/emotional/sensory/musical routing**. This confirms the reviewer's concern: edge types will be entirely hand-assigned (likely via an LLM pass or heuristic rules on fact text), which means your results about "which edge type fades fastest" are only as good as that labeling step, and should be reported as a limitation, not ground truth.

The multi-evidence QA pairs are a decent candidate for **non-trivial associative ground-truth edges** (two facts needed jointly to answer one question, rather than linked by surface semantic similarity) — worth considering as your actual edge-construction signal instead of (or alongside) event timeline links.

## 5. Graph size — **Confirmed small, but not necessarily disqualifying**

Checked directly: 20 speaker-level fact-graphs (2 speakers × 10 conversations), sizes ranging from **82 to 172 facts/nodes per speaker** (avg 127).

**Verdict: partially confirmed.** This is not "a few dozen nodes" as the reviewer guessed — it's closer to 100-170 per graph, which is actually in a normal range for small-graph GNN benchmarks (e.g. molecular graph datasets routinely use 20-50 nodes/graph and still train fine, just across many graphs). The real issue is less "GNN on a tiny graph" and more **only 20 independent graph instances total** for whatever split you use (train/val/test) — that's a small-N problem for generalization claims, not a graph-size problem. Worth being explicit in the writeup that evaluation will need to pool across conversations/speakers rather than treat each as a one-off case study, and that statistical claims should account for N=20.

## 6. Degree-threshold baseline likely very strong — **High-priority experiment, should run immediately**

This follows directly from point 1: since your damage rule is "remove edges → node becomes lost," a trained or even untrained degree/weighted-degree threshold is almost guaranteed to solve node classification near-perfectly, by construction. The reviewer's suggestion to add this baseline is really a restatement of point 1 — run it first, as a sanity check, before building anything else. If a simple threshold gets near-100%, the GNN/task needs redesigning (hide degree info, change the label definition, or change what's observed) before more work is invested.

## 7. MLP-on-text-embeddings baseline, GCN-without-types baseline — **Reasonable and cheap, no data concerns**

No issue — standard ablation baselines, feasible with the data as-is (facts have text, embeddings are trivial to generate).

## 8. Temporal / snapshot framing as the "innovation" angle — **Feasible, data supports it directly**

The data naturally has a session timeline with dates (`session_N_date_time`), so building snapshots of the damaged graph over time to forecast "what becomes lost next" is directly supported by the data structure already in hand. This seems like a genuinely good pivot suggestion — more interesting than plain R-GCN and avoids some of the circularity concern if framed as *forecasting future damage from the trajectory so far* rather than *reading off current damage*.

## 9. Related work count (15-20 refs) — **Not a data question, just a scope requirement**

No way to verify from data; it's a hard requirement from the course logistics (3-4 refs/person × 5 people). Just a to-do.

## 10. No experiment currently defined for link prediction — **Confirmed gap**

Checked: E1/E2/E3 in the proposal are all about node classification reachability. Nothing explicitly tests link prediction performance (AUC/AP were mentioned in Evaluation but never tied to a numbered experiment). Needs at least one experiment, ideally the "predict which damaged/removed links should be restored" framing from point 3.

---

## Priority ranking (most → least urgent to resolve before building anything)

1. **Fix the circularity (point 1)** — decide now what's hidden at test time, before any model is built, since this determines whether the whole task is well-posed.
2. **Run the degree-threshold baseline (point 6)** — fast, and will immediately tell you if point 1 is a real problem in practice.
3. **Clarify link prediction's relationship to node classification + add its experiment (points 3, 10)** — cheap writeup fix.
4. **Decide the edge-type assignment method and be upfront about it being hand-assigned (point 4)** — affects every downstream result.
5. **Design the realistic-vs-random control carefully (point 2)** — affects E1 validity.
6. **Acknowledge N=20 graph instances as a scope/generalization limitation (point 5)** — lower urgency, just needs honest framing.
7. Everything else (baselines, temporal pivot, refs) is incremental scope work, not a structural risk.
