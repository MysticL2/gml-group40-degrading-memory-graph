"""Train or fit one model on the simulated patients, score it on val and test, save a json.

    python src/run.py --model gps --seed 0 [--patients 500] [--set lr=3e-4 --set hidden=128] [--tag NAME] [--verbose]
    python src/run.py --model common|session|bayes|neighbour --seed 0
    python src/run.py --summary        (table over every outputs/results/*.json)

--seed is the TRAINING seed (model init, batch order). The patients are always the same: simulator
seeds from split_seeds(--patients), so every model sees the same train / val / test patients.
Choose settings on val only; test is for the final table.

Cues (gps and neighbour only) are scored two ways, each its own block in the json:
    end_to_end       cues for the memories the model itself calls hard to reach
    given_true_hard  cues asked for the TRUE hard memories, to score the cue apart from Task 1
"""
import argparse
import glob
import hashlib
import json
import os
import subprocess
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from baselines import BayesRecall, CueRule, MostCommon, NeighbourRule, SessionRule
from config import GT_PATIENTS
from evaluate import cue_metrics, evaluate
from features import base_data, load_calvin, make_patients
from simulate import DEFAULTS, split_seeds

ROOT = os.path.join(os.path.dirname(__file__), "..")
RESULTS = os.path.join(ROOT, "outputs", "results")
RULES = {"common": MostCommon, "session": SessionRule, "bayes": BayesRecall, "neighbour": NeighbourRule}
# settings that train_gps does not read: they act on the features or the patients, not the model
NOT_TRAINING = {"patients", "pca_dim", "rwse_steps"}


def parse_value(text):
    """'3' -> 3, '3e-4' -> 0.0003, anything else stays a string."""
    for kind in (int, float):
        try:
            return kind(text)
        except ValueError:
            pass
    return text


def parse_sets(pairs):
    """['lr=3e-4', 'hidden=128'] -> {'lr': 0.0003, 'hidden': 128}."""
    out = {}
    for pair in pairs or []:
        key, sep, value = pair.partition("=")
        if not sep:
            raise SystemExit(f"--set needs key=value, got {pair!r}")
        out[key.strip().lower()] = parse_value(value.strip())
    bad = set(out) & NOT_TRAINING
    if bad:
        raise SystemExit(f"--set cannot change {sorted(bad)} (use --patients, or edit config.py)")
    return out


def simulator_version():
    """Last commit that touched src/simulate.py ("" if none) and the first 12 hex of its sha256."""
    try:
        commit = subprocess.run(["git", "log", "-1", "--format=%h", "--", "src/simulate.py"], cwd=ROOT,
                                capture_output=True, text=True).stdout.strip()
    except OSError:
        commit = ""
    with open(os.path.join(ROOT, "src", "simulate.py"), "rb") as f:
        sha = hashlib.sha256(f.read()).hexdigest()[:12]
    return commit, sha


def true_hard(d):
    """The TRUE hard-to-reach memories of a patient. Uses y, so it is for EVALUATION ONLY: it chooses which
    memories get a cue in the "given_true_hard" block; it never enters a model or a prediction."""
    return [int(i) for i in np.flatnonzero(d.y.numpy() == 1)]


def run_gps(g, train, val, test, seed, overrides, verbose):
    """Train, then (node preds, edge scores, cue blocks) for val and test, and extras for the json."""
    from gps import predict, predict_cue, train_gps

    model, history = train_gps(train, val, seed=seed, verbose=verbose, **overrides)
    preds = {}
    for name, data in (("val", val), ("test", test)):
        outputs = predict(model, data)
        cues = {"end_to_end": [predict_cue(g, d, p, e) for d, (p, e) in zip(data, outputs)],
                "given_true_hard": [predict_cue(g, d, p, e, memories=true_hard(d))
                                    for d, (p, e) in zip(data, outputs)]}
        preds[name] = ([p.argmax(-1) for p, _ in outputs], [e for _, e in outputs], cues)
    best = max(range(len(history)), key=lambda k: history[k]["val_f1"])  # first epoch with the top val F1
    extra = {"history": history, "best_epoch": history[best]["epoch"], "epochs_run": len(history),
             "parameters": int(sum(p.numel() for p in model.parameters()))}
    return preds, extra


def run_rule(g, name, train, val, test):
    """Fit one rule on train, then (node preds, edge scores, cue blocks or None) for val and test."""
    rule = RULES[name](g).fit(train)
    cue_rule = CueRule(g).fit(train) if name == "neighbour" else None
    preds = {}
    for split, data in (("val", val), ("test", test)):
        cues = None
        if cue_rule is not None:
            cues = {"end_to_end": [cue_rule.predict_cues(d) for d in data],
                    "given_true_hard": [cue_rule.predict_cues(d, memories=true_hard(d)) for d in data]}
        preds[split] = ([rule.predict_nodes(d) for d in data], [rule.predict_edges(d) for d in data], cues)
    return preds, {"parameters": 0}


def score(data, nodes, edges, cues):
    """Task 1 and 2 metrics, plus one cue block per way of asking for cues."""
    out = evaluate(data, nodes, edges)
    if cues is not None:
        out["cues"] = {way: cue_metrics(data, c) for way, c in cues.items()}
    return out


def fmt(v, digits=3):
    return "-" if v is None else f"{v:.{digits}f}"


def print_run(out):
    t = out["test"]
    print(f"\n{out['model']}{'_' + out['tag'] if out['tag'] else ''} seed {out['seed']}  "
          f"(test, {t['n_patients']} patients)")
    print(f"  macro-F1 unrevealed {fmt(t['macro_f1_unrevealed'])}  revealed {fmt(t['macro_f1_revealed'])}  "
          f"all {fmt(t['macro_f1_all'])}   (val unrevealed {fmt(out['val']['macro_f1_unrevealed'])})")
    print("  per-class F1 unrevealed  " + "  ".join(f"{k} {fmt(v)}" for k, v in
                                                    t["per_class_f1_unrevealed"].items()))
    print(f"  edge AUROC {fmt(t['edge_auroc_broken'])}  AP {fmt(t['edge_ap_broken'])}")
    for way, c in t.get("cues", {}).items():
        print(f"  cue {way:<16} valid {fmt(c['cue_valid_rate'])}  coverage {fmt(c['cue_coverage'])}  "
              f"valid|covered {fmt(c['cue_valid_given_coverage'])}  Hit@1 {fmt(c['cue_hit1'])}")
    print(f"  time {out['train_seconds']:.1f} s" +
          (f"  best epoch {out['best_epoch']} of {out['epochs_run']}" if "best_epoch" in out else ""))


def run(args):
    import gps

    if args.set and args.model != "gps":
        raise SystemExit("--set only applies to --model gps")
    overrides = parse_sets(args.set)
    split = split_seeds(args.patients)
    g = load_calvin()
    base = base_data(g)
    train, val, test = (make_patients(g, split[k], base) for k in ("train", "val", "test"))

    start = time.time()
    if args.model == "gps":
        preds, extra = run_gps(g, train, val, test, args.seed, overrides, args.verbose)
    else:
        preds, extra = run_rule(g, args.model, train, val, test)
    seconds = time.time() - start

    settings = gps.settings(**overrides)
    settings["patients"] = args.patients
    commit, sha = simulator_version()
    out = {
        "model": args.model, "seed": args.seed, "tag": args.tag,
        "settings": {"gt": settings, "overrides": overrides, "simulator": DEFAULTS},
        "simulator_commit": commit, "simulator_sha256": sha,
        "split": {k: len(v) for k, v in split.items()},
        "train_seconds": seconds,
        "test": score(test, *preds["test"]),
        "val": score(val, *preds["val"]),
        **extra,
    }
    os.makedirs(RESULTS, exist_ok=True)
    name = f"{args.model}{'_' + args.tag if args.tag else ''}_seed{args.seed}.json"
    path = os.path.join(RESULTS, name)
    with open(path, "w") as f:
        json.dump(out, f, indent=1)
    print_run(out)
    print(f"  saved {os.path.relpath(path, ROOT)}")


def mean_std(values):
    values = [v for v in values if v is not None]
    if not values:
        return "-"
    return f"{np.mean(values):.3f} ± {np.std(values):.3f}"


def cue(r, way):
    return r["test"].get("cues", {}).get(way, {}).get("cue_valid_rate")


def summary():
    """One row per model/tag: mean ± std over seeds of the main test numbers and the val F1."""
    rows = {}
    for path in sorted(glob.glob(os.path.join(RESULTS, "*.json"))):
        with open(path) as f:
            r = json.load(f)
        rows.setdefault(r["model"] + (f"_{r['tag']}" if r.get("tag") else ""), []).append(r)
    if not rows:
        print("no results in outputs/results/")
        return
    cols = [("test F1 unrev", lambda r: r["test"]["macro_f1_unrevealed"]),
            ("test F1 all", lambda r: r["test"]["macro_f1_all"]),
            ("test edge AUROC", lambda r: r["test"]["edge_auroc_broken"]),
            ("cue valid|true hard", lambda r: cue(r, "given_true_hard")),
            ("cue valid e2e", lambda r: cue(r, "end_to_end")),
            ("val F1 unrev", lambda r: r["val"]["macro_f1_unrevealed"])]
    width = max(12, max(len(k) for k in rows))
    print(f"{'model':<{width}} {'seeds':>5}  " + "  ".join(f"{c:<19}" for c, _ in cols))
    for key, runs in rows.items():
        cells = [mean_std([get(r) for r in runs]) for _, get in cols]
        print(f"{key:<{width}} {len(runs):>5}  " + "  ".join(f"{c:<19}" for c in cells))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", choices=["gps", *RULES])
    p.add_argument("--seed", type=int, default=0, help="training seed (the patients do not change)")
    p.add_argument("--patients", type=int, default=GT_PATIENTS)
    p.add_argument("--set", action="append", metavar="KEY=VALUE", help="override a GT_* setting (gps only)")
    p.add_argument("--tag", default=None)
    p.add_argument("--verbose", action="store_true")
    p.add_argument("--summary", action="store_true")
    args = p.parse_args()
    if args.summary:
        summary()
    elif args.model:
        run(args)
    else:
        p.error("give --model or --summary")


if __name__ == "__main__":
    main()
