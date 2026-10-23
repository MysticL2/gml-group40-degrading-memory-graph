"""The graph transformer (GraphGPS, Rampášek et al. 2022) for the degrading memory graph.

One graph per simulated patient. The model sees only the healthy graph (x, pe, edges) and the answer
counts of the revealed memories (obs). It predicts, for every memory, accessible / hard / lost, and for
every healthy link the chance that it is broken. See GRAPH_TRANSFORMER.md, sections 4 and 5.

    model, history = train_gps(train_patients, val_patients)
    outputs = predict(model, test_patients)          # [(node_probs [n, 3], edge_broken_probs [m]), ...]
    cues = predict_cue(g, data, *outputs[0])         # {hard memory: (via, cue)}
"""
import contextlib
import copy
import math
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import f1_score, roc_auc_score
from torch import nn
from torch_geometric.loader import DataLoader
from torch_geometric.nn import GINEConv, GPSConv

sys.path.insert(0, os.path.dirname(__file__))
import config
from config import (GT_ATTN_DROPOUT, GT_DROPOUT, GT_HEADS, GT_HIDDEN, GT_LAYERS, SEED)
from simulate import units

# The only fields of a patient that enter the model. Labels and eval fields (y, edge_y, revealed, hops,
# cut_off, cue_first) never do.
MODEL_INPUTS = ("x", "obs", "pe", "edge_index", "edge_attr", "und_edge_index", "und_edge_attr", "batch")


def mlp(*sizes):
    """Linear layers with ReLU in between (none after the last)."""
    layers = []
    for a, b in zip(sizes[:-1], sizes[1:]):
        layers += [nn.Linear(a, b), nn.ReLU()]
    return nn.Sequential(*layers[:-1])


class GPSModel(nn.Module):
    """Input encoders, `layers` GPS layers (GINE + multi-head attention), a node head and an edge head."""

    def __init__(self, node_dim, edge_dim=8, obs_dim=2, pe_dim=16, hidden=GT_HIDDEN, layers=GT_LAYERS,
                 heads=GT_HEADS, dropout=GT_DROPOUT, attn_dropout=GT_ATTN_DROPOUT):
        super().__init__()
        if hidden % 4:
            raise ValueError(f"hidden must be a multiple of 4, not {hidden}")
        self.x_enc = nn.Linear(node_dim, hidden // 2)
        self.obs_enc = nn.Linear(obs_dim, hidden // 4)
        self.pe_enc = mlp(pe_dim, hidden // 4, hidden // 4)
        self.edge_enc = nn.Linear(edge_dim, hidden)  # shared by edge_attr and und_edge_attr
        self.layers = nn.ModuleList(
            GPSConv(hidden, GINEConv(mlp(hidden, hidden, hidden), edge_dim=hidden), heads=heads,
                    dropout=dropout, attn_type="multihead", attn_kwargs={"dropout": attn_dropout},
                    norm="batch_norm")
            for _ in range(layers))
        self.node_head = mlp(hidden, hidden, 3)
        self.edge_head = mlp(3 * hidden, hidden, 1)

    def forward(self, x, obs, pe, edge_index, edge_attr, und_edge_index, und_edge_attr, batch):
        """Returns node_logits [N, 3] and edge_logits [M] (logit that the link is BROKEN)."""
        h = torch.cat([self.x_enc(x), self.obs_enc(obs), self.pe_enc(pe)], dim=-1)
        e = self.edge_enc(edge_attr)
        for layer in self.layers:
            h = layer(h, edge_index, batch, edge_attr=e)
        a, b = h[und_edge_index[0]], h[und_edge_index[1]]
        pair = torch.cat([a * b, (a - b).abs(), self.edge_enc(und_edge_attr)], dim=-1)  # symmetric in a, b
        return self.node_head(h), self.edge_head(pair).squeeze(-1)


def model_inputs(data):
    """The MODEL_INPUTS fields of a (batched) Data, as keyword arguments for GPSModel.forward."""
    batch = getattr(data, "batch", None)
    if batch is None:
        batch = torch.zeros(data.num_nodes, dtype=torch.long)
    out = {key: data[key] for key in MODEL_INPUTS if key != "batch"}
    out["batch"] = batch
    return out


def settings(**overrides):
    """Every GT_* setting from config by lower-case name (gt_lr -> lr), with overrides applied."""
    out = {name[3:].lower(): getattr(config, name) for name in dir(config) if name.startswith("GT_")}
    unknown = set(overrides) - set(out)
    if unknown:
        raise ValueError(f"unknown settings: {sorted(unknown)}")
    return {**out, **overrides}


def class_weights(patients):
    """Node class weights proportional to 1 / frequency over the patients, mean 1."""
    counts = torch.bincount(torch.cat([d.y for d in patients]), minlength=3).float().clamp(min=1)
    w = 1 / counts
    return w / w.mean()


def broken_pos_weight(patients):
    """pos_weight for the broken class: #working links / #broken links over the patients."""
    works = torch.cat([d.edge_y for d in patients]).sum().item()
    broken = sum(d.edge_y.numel() for d in patients) - works
    return torch.tensor(works / broken if broken else 1.0)


def lr_factor(epoch, warmup, epochs):
    """Linear warm-up for `warmup` epochs, then cosine down to 0 at `epochs`."""
    if epoch < warmup:
        return (epoch + 1) / warmup
    return 0.5 * (1 + math.cos(math.pi * (epoch - warmup) / max(1, epochs - warmup)))


def scores(model, patients, batch_size):
    """Val macro-F1 over unrevealed memories (pooled) and edge AUROC for broken (None if one class)."""
    outputs = predict(model, patients, batch_size)
    y_true, y_pred, broken, p_broken = [], [], [], []
    for d, (node_probs, edge_probs) in zip(patients, outputs):
        hidden = ~d.revealed
        y_true.append(d.y[hidden])
        y_pred.append(node_probs.argmax(-1)[hidden])
        broken.append(1 - d.edge_y)
        p_broken.append(edge_probs)
    y_true, y_pred = torch.cat(y_true).numpy(), torch.cat(y_pred).numpy()
    broken, p_broken = torch.cat(broken).numpy(), torch.cat(p_broken).numpy()
    f1 = f1_score(y_true, y_pred, labels=[0, 1, 2], average="macro", zero_division=0)
    auroc = roc_auc_score(broken, p_broken) if len(np.unique(broken)) == 2 else None
    return float(f1), None if auroc is None else float(auroc)


@contextlib.contextmanager
def deterministic():
    """Use torch's deterministic kernels inside the block (scatter sums otherwise vary in the last bits
    when the CPU is busy), then restore the caller's setting."""
    before, warn = torch.are_deterministic_algorithms_enabled(), torch.is_deterministic_algorithms_warn_only_enabled()
    torch.use_deterministic_algorithms(True, warn_only=True)
    try:
        yield
    finally:
        torch.use_deterministic_algorithms(before, warn_only=warn)


def train_gps(train, val, seed=SEED, verbose=False, **overrides):
    """Train a GPSModel on the train patients, early stopping on val macro-F1 over unrevealed memories.
    Any GT_* setting can be overridden by lower-case name (lr=3e-4, hidden=128, epochs=50, ...).
    Returns (model with the best weights, history: one dict per epoch)."""
    with deterministic():
        return _train(train, val, seed, verbose, settings(**overrides))


def _train(train, val, seed, verbose, cfg):
    """The training loop of train_gps."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    gen = torch.Generator().manual_seed(seed)
    first = train[0]
    model = GPSModel(first.x.shape[1], first.edge_attr.shape[1], first.obs.shape[1], first.pe.shape[1],
                     hidden=cfg["hidden"], layers=cfg["layers"], heads=cfg["heads"], dropout=cfg["dropout"],
                     attn_dropout=cfg["attn_dropout"])
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda e: lr_factor(e, cfg["warmup"], cfg["epochs"]))
    loader = DataLoader(train, batch_size=cfg["batch"], shuffle=True, generator=gen)
    weight, pos_weight = class_weights(train), broken_pos_weight(train)

    history, best, best_state, waited = [], -1.0, None, 0
    for epoch in range(cfg["epochs"]):
        model.train()
        total, graphs = 0.0, 0
        for b in loader:
            node_logits, edge_logits = model(**model_inputs(b))
            node_loss = F.cross_entropy(node_logits, b.y, weight=weight, reduction="sum") / b.y.numel()
            edge_loss = F.binary_cross_entropy_with_logits(edge_logits, 1 - b.edge_y, pos_weight=pos_weight)
            loss = node_loss + cfg["edge_loss_weight"] * edge_loss
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), cfg["clip"])
            opt.step()
            total += loss.item() * b.num_graphs
            graphs += b.num_graphs
        lr = opt.param_groups[0]["lr"]
        sched.step()
        f1, auroc = scores(model, val, cfg["batch"])
        history.append({"epoch": epoch, "loss": total / graphs, "val_f1": f1, "val_edge_auroc": auroc,
                        "lr": lr})
        if f1 > best:
            best, best_state, waited = f1, copy.deepcopy(model.state_dict()), 0
        else:
            waited += 1
        if verbose and (epoch % 10 == 0 or waited >= cfg["patience"]):
            print(f"epoch {epoch:3d}  loss {total / graphs:.4f}  val F1 {f1:.3f}  "
                  f"edge AUROC {auroc if auroc is None else round(auroc, 3)}  best {best:.3f}")
        if waited >= cfg["patience"]:
            break
    model.load_state_dict(best_state)
    model.eval()
    return model, history


@torch.no_grad()
@deterministic()
def predict(model, data_list, batch_size=config.GT_BATCH):
    """Per patient: (softmax node probs [n, 3], sigmoid broken probs [m]), in eval mode."""
    model.eval()
    out = []
    for b in DataLoader(data_list, batch_size=batch_size, shuffle=False):
        node_logits, edge_logits = model(**model_inputs(b))
        node_probs = node_logits.softmax(-1).split(torch.bincount(b.batch, minlength=b.num_graphs).tolist())
        edge_sizes = torch.bincount(b.batch[b.und_edge_index[0]], minlength=b.num_graphs).tolist()
        edge_probs = edge_logits.sigmoid().split(edge_sizes)
        out += list(zip(node_probs, edge_probs))
    return out


def predict_cue(g, data, node_probs, edge_broken_probs, memories=None):
    """For one patient: {memory: (via, cue)}, the healthy link most likely to lead to an accessible memory in
    one step. via is a telling of the memory (the memory itself or a retelling), cue is outside its unit.
    Score = (1 - p_broken(via, cue)) * P(cue accessible); ties go to the lowest (cue, via).
    memories=None scores the memories predicted hard; a memory with no candidate link is skipped."""
    if memories is None:
        memories = [i for i, lab in enumerate(node_probs.argmax(-1).tolist()) if lab == 1]
    unit_of = {i: u for u, members in units(g).items() for i in members}
    p_ok = node_probs[:, 0].tolist()
    best = {}  # unit -> {(via, cue): score}
    for (a, b), pb in zip(data.und_edge_index.t().tolist(), edge_broken_probs.tolist()):
        if unit_of[a] == unit_of[b]:
            continue  # a link inside one retold story is never a cue
        for via, cue in ((a, b), (b, a)):
            best.setdefault(unit_of[via], {})[(via, cue)] = (1 - pb) * p_ok[cue]
    cues = {}
    for i in memories:
        links = best.get(unit_of[int(i)])
        if links:
            via, cue = max(links, key=lambda k: (links[k], -k[1], -k[0]))
            cues[int(i)] = (int(via), int(cue))
    return cues
