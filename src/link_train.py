"""Training, scores and the cue ranking for the task 2 link scorer."""

from collections import defaultdict
from dataclasses import asdict

import torch
from sklearn.metrics import average_precision_score, roc_auc_score
from torch_geometric.loader import DataLoader

from gcn_data import TARGET_TO_ID
from gcn_train import TrainingConfig, _save_checkpoint, set_random_seed


LINK_SUBSETS = ("unobserved", "observed", "all")
CUE_SUBSETS = ("all", "unobserved")
HARD = TARGET_TO_ID["hard"]


def link_scores(probabilities, working):
    """ROC-AUC and average precision of one collection of links ("working" is the positive class).

    Both are None when the links are all working or all broken, since neither is defined then.
    """
    probabilities = torch.as_tensor(probabilities, dtype=torch.float32).detach().cpu()
    working = torch.as_tensor(working, dtype=torch.float32).detach().cpu()
    if probabilities.shape != working.shape or probabilities.ndim != 1:
        raise ValueError("probabilities and working must be one-dimensional and the same shape")

    n = working.numel()
    report = {"n": int(n), "share_working": None, "roc_auc": None, "average_precision": None}
    if n == 0:
        return report
    report["share_working"] = float(working.mean())
    if 0 < working.sum() < n:
        report["roc_auc"] = float(roc_auc_score(working.numpy(), probabilities.numpy()))
        report["average_precision"] = float(
            average_precision_score(working.numpy(), probabilities.numpy())
        )
    return report


def link_metrics(probabilities, working, observed):
    """Scores for all links, links with neither end asked (unobserved) and the rest (observed)."""
    observed = torch.as_tensor(observed, dtype=torch.bool).detach().cpu()
    probabilities = torch.as_tensor(probabilities).detach().cpu()
    working = torch.as_tensor(working).detach().cpu()
    return {
        "unobserved": link_scores(probabilities[~observed], working[~observed]),
        "observed": link_scores(probabilities[observed], working[observed]),
        "all": link_scores(probabilities, working),
    }


def cue_hits(probabilities, link_index, working, labels, hops, story_index, revealed,
             endpoint_weight=None):
    """Count, for every truly hard memory, whether its top-scored link is a working cue.

    A hard memory's candidates are its links to memories outside its own story. The top-scored
    candidate is a hit when that link works and the memory at its other end is accessible, or is
    hard and closer to an accessible memory (fewer hops), so following it leads to something the
    person can recall. A memory with no such candidate cannot be hit by any ranking: it is counted
    in "hard" but not in "with_valid_cue". Returns counts for all and for unobserved memories.

    With ``endpoint_weight`` (one number per memory, for example task 1's predicted chance that
    a memory is accessible), a candidate is ranked by its link score times the weight of the
    memory at its other end, instead of by its link score alone.
    """
    weight = None
    if endpoint_weight is not None:
        weight = torch.as_tensor(endpoint_weight).detach().cpu().tolist()
    probabilities = torch.as_tensor(probabilities).detach().cpu().tolist()
    pairs = torch.as_tensor(link_index).detach().cpu().t().tolist()
    working = torch.as_tensor(working).detach().cpu().tolist()
    labels = torch.as_tensor(labels).detach().cpu().tolist()
    hops = torch.as_tensor(hops).detach().cpu().tolist()
    story = torch.as_tensor(story_index).detach().cpu().tolist()
    revealed = torch.as_tensor(revealed).detach().cpu().tolist()

    # each memory's links to other stories, as (link number, other end)
    candidates = defaultdict(list)
    for number, (a, b) in enumerate(pairs):
        if story[a] == story[b]:
            continue
        candidates[a].append((number, b))
        candidates[b].append((number, a))

    counts = {subset: {"hard": 0, "with_valid_cue": 0, "hits": 0} for subset in CUE_SUBSETS}
    for memory, label in enumerate(labels):
        if label != HARD:
            continue
        subsets = ("all",) if revealed[memory] else CUE_SUBSETS
        options = candidates[memory]
        valid = [working[number] == 1 and hops[other] < hops[memory] for number, other in options]
        # the highest score wins; with equal scores, the first link in graph order
        def rank(k):
            number, other = options[k]
            return probabilities[number] * (1.0 if weight is None else weight[other])

        best = max(range(len(options)), key=rank, default=None)
        for subset in subsets:
            counts[subset]["hard"] += 1
            if any(valid):
                counts[subset]["with_valid_cue"] += 1
                counts[subset]["hits"] += int(valid[best])
    return counts


def summarise_cues(counts):
    """hit@1 (hits among memories that have a valid cue) and the share that has one."""
    report = {}
    for subset, values in counts.items():
        report[subset] = {
            **values,
            "hit_at_1": values["hits"] / values["with_valid_cue"] if values["with_valid_cue"] else None,
            "share_with_valid_cue": (
                values["with_valid_cue"] / values["hard"] if values["hard"] else None
            ),
        }
    return report


def link_pos_weight(training_graphs):
    """Weight of a working link in the loss, so working and broken links count equally overall.

    Calculated from training links only.
    """
    if not training_graphs:
        raise ValueError("at least one training graph is required")
    working = torch.cat([data.link_y for data in training_graphs])
    n_working = float(working.sum())
    n_broken = float(working.numel() - n_working)
    if n_working == 0 or n_broken == 0:
        return torch.tensor(1.0)
    return torch.tensor(n_broken / n_working)


def train_link_epoch(model, loader, optimizer, criterion, device):
    """Run one optimisation epoch and return mean loss per link."""
    model.train()
    loss_sum = 0.0
    link_count = 0
    for batch in loader:
        batch = batch.to(device)
        optimizer.zero_grad()
        logits = model(batch.x, batch.edge_index, batch.link_index, batch.link_attr)
        loss = criterion(logits, batch.link_y)
        loss.backward()
        optimizer.step()
        loss_sum += loss.item() * batch.link_y.numel()
        link_count += batch.link_y.numel()
    if link_count == 0:
        raise ValueError("training loader produced no links")
    return loss_sum / link_count


def _add_counts(total, counts):
    for subset, values in counts.items():
        for key, value in values.items():
            total[subset][key] += value


@torch.no_grad()
def evaluate_links(model, loader, criterion, device, node_model=None):
    """Evaluate a loader: pooled loss, link scores and the cue ranking.

    With ``node_model`` (a trained task 1 model), the cue ranking is also done by link score
    times the task 1 model's predicted chance that the memory at the other end is accessible,
    reported as "cues_with_task1". The task 1 model only reads the same inputs (x, edge_index).
    """
    model.eval()
    if node_model is not None:
        node_model.eval()
    loss_sum = 0.0
    parts = defaultdict(list)
    counts = {subset: {"hard": 0, "with_valid_cue": 0, "hits": 0} for subset in CUE_SUBSETS}
    counts_with_task1 = {
        subset: {"hard": 0, "with_valid_cue": 0, "hits": 0} for subset in CUE_SUBSETS
    }

    for batch in loader:
        batch = batch.to(device)
        logits = model(batch.x, batch.edge_index, batch.link_index, batch.link_attr)
        loss_sum += criterion(logits, batch.link_y).item() * batch.link_y.numel()
        probabilities = torch.sigmoid(logits)
        parts["probabilities"].append(probabilities.cpu())
        parts["working"].append(batch.link_y.cpu())
        parts["observed"].append(batch.link_observed.cpu())

        targets = (batch.link_index, batch.link_y, batch.y, batch.hops, batch.story_index,
                   batch.revealed)
        _add_counts(counts, cue_hits(probabilities, *targets))
        if node_model is not None:
            accessible = torch.softmax(node_model(batch.x, batch.edge_index), dim=-1)[
                :, TARGET_TO_ID["accessible"]
            ]
            _add_counts(
                counts_with_task1, cue_hits(probabilities, *targets, endpoint_weight=accessible)
            )

    n_links = sum(part.numel() for part in parts["working"])
    if n_links == 0:
        raise ValueError("evaluation loader produced no links")
    report = {
        "loss": loss_sum / n_links,
        "metrics": link_metrics(
            torch.cat(parts["probabilities"]),
            torch.cat(parts["working"]),
            torch.cat(parts["observed"]),
        ),
        "cues": summarise_cues(counts),
    }
    if node_model is not None:
        report["cues_with_task1"] = summarise_cues(counts_with_task1)
    return report


def primary_link_score(report):
    """The validation score used for checkpointing: ROC-AUC on unobserved links."""
    score = report["metrics"]["unobserved"]["roc_auc"]
    if score is None:
        raise ValueError("cannot compute ROC-AUC on unobserved links: they are all one class")
    return score


def fit_links(model, training_graphs, validation_graphs, checkpoint_path, config=None, device="cpu"):
    """Train with weighted binary cross-entropy, validation checkpointing and early stopping.

    As for task 1, test graphs are not accepted here, and the best checkpoint (by validation
    ROC-AUC on unobserved links) is restored into ``model`` before returning.
    """
    config = config or TrainingConfig()
    config.validate()
    if not training_graphs:
        raise ValueError("training_graphs cannot be empty")
    if not validation_graphs:
        raise ValueError("validation_graphs cannot be empty")

    set_random_seed(config.seed)
    device = torch.device(device)
    model.to(device)

    generator = torch.Generator().manual_seed(config.seed)
    train_loader = DataLoader(
        training_graphs, batch_size=config.batch_size, shuffle=True, generator=generator
    )
    validation_loader = DataLoader(validation_graphs, batch_size=config.batch_size, shuffle=False)

    pos_weight = link_pos_weight(training_graphs).to(device)
    criterion = torch.nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.Adam(
        model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay
    )

    best_score = float("-inf")
    best_epoch = None
    epochs_without_improvement = 0
    history = []

    for epoch in range(1, config.max_epochs + 1):
        training_loss = train_link_epoch(model, train_loader, optimizer, criterion, device)
        validation = evaluate_links(model, validation_loader, criterion, device)
        score = primary_link_score(validation)
        history.append(
            {
                "epoch": epoch,
                "train_loss": float(training_loss),
                "val_loss": float(validation["loss"]),
                "val_unobserved_roc_auc": float(score),
            }
        )

        if score > best_score + config.min_delta:
            best_score = score
            best_epoch = epoch
            epochs_without_improvement = 0
            _save_checkpoint(
                checkpoint_path,
                {
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "epoch": epoch,
                    "validation_score": float(score),
                    "pos_weight": float(pos_weight),
                    "config": asdict(config),
                },
            )
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= config.patience:
                break

    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    return {
        "best_epoch": best_epoch,
        "best_validation_score": float(best_score),
        "epochs_ran": len(history),
        "history": history,
        "pos_weight": float(pos_weight),
        "checkpoint_path": str(checkpoint_path),
    }
