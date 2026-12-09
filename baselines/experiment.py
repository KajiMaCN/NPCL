"""Single-fold training and checkpoint replay for the matched baselines."""

from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from npcl.data import Dataset
from npcl.engine import evaluate, predict, save_json, set_seed
from npcl.metrics import classification
from npcl.model import TypeLocalEncoder
from . import biopathnet
from .operators import SOTA_MODELS


def build(c, ds, device):
    width = ds.data["x"].shape[1]
    if c["model"] == "biopathnet":
        model = biopathnet.PathNet(width, c["width"], c["depth"]).to(device)
        model.rotating = ds.rotating
    else:
        model = SOTA_MODELS[c["model"]](
            width, hidden_dim=c["width"], num_layers=c["depth"], dropout=c["dropout"]
        ).to(device)
        if ds.rotating:
            model.encoder = TypeLocalEncoder(c["width"]).to(device)
    return model


def prepare(model, graph):
    return graph if isinstance(model, biopathnet.PathNet) else model.prepare_graph(graph)


def score_fold(model, ds, graph, prepared):
    if isinstance(model, biopathnet.PathNet):
        return evaluate(model, ds, graph, prepared, 4)
    # The original NoncoRNA adapter predicts classification pairs in one source
    # batch and ranks each source separately; keep these layouts even for ties.
    return evaluate(model, ds, graph, prepared, len(ds.sources) if ds.rotating else 32,
                    ranking_batch_size=1 if ds.rotating else 32)


def replay(c, data_root, fold, device, checkpoint):
    ds = Dataset(Path(data_root) / c["dataset"], fold)
    model = build(c, ds, device)
    state = torch.load(checkpoint, weights_only=True, map_location="cpu")
    model.load_state_dict(state.get("model_state", state), strict=True)
    graph = ds.graph(ds.split["train_positive"], device)
    return score_fold(model, ds, graph, prepare(model, graph))[0]


def train(c, data_root, output, fold, device):
    if c["model"] == "npcl":
        from npcl.engine import train as train_npcl
        return train_npcl({k: v for k, v in c.items() if k != "model"},
                          data_root, output, fold, device)
    if c["model"] == "biopathnet":
        return biopathnet.train(c, data_root, output, fold, device)
    ds = Dataset(Path(data_root) / c["dataset"], fold)
    seed = c["seed"] + (fold - 1 if ds.rotating else 0)
    set_seed(seed)
    model = build(c, ds, device)
    positive = ds.split["train_positive"]
    graph = ds.graph(positive, device)
    prepared = prepare(model, graph)
    rotations = []
    if ds.rotating:
        for i in range(4):
            g = ds.graph(positive[ds.split["assignment"] != i], device)
            rotations.append((g, prepare(model, g)))
    directory = Path(output) / c["dataset"] / f"fold{fold}"
    directory.mkdir(parents=True, exist_ok=False)
    save_json(directory / "config.json", c)
    opt = torch.optim.AdamW(model.parameters(), lr=c["lr"], weight_decay=c["weight_decay"])
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=.5,
                                                         patience=8, min_lr=1e-6)
    best = ref = -float("inf")
    stale = 0
    for epoch in range(1, c["epochs"] + 1):
        _, links, labels = biopathnet.epoch_inputs(ds, c, fold, epoch)
        sources = np.unique(links[:, 0])
        if ds.rotating:
            g, p = rotations[(epoch - 1) % 4]
            batch = len(sources)
        else:
            g, p, batch = graph, prepared, 16
            np.random.default_rng(c["seed"] * 1000 + epoch).shuffle(sources)
        model.train()
        for start in range(0, len(sources), batch):
            selected = np.sort(sources[start:start + batch])
            rows = np.concatenate([np.flatnonzero(links[:, 0] == s) for s in selected])
            opt.zero_grad(set_to_none=True)
            scores = model.score_links(model.encode_nodes(g), p, torch.as_tensor(selected, device=device),
                                       torch.as_tensor(links[rows], device=device))
            if ds.rotating:
                # Restore the original shuffled order before the single BCE reduction.
                scores = scores[np.argsort(rows)]
                y = labels
            else:
                y = labels[rows]
            loss = F.binary_cross_entropy_with_logits(scores, torch.as_tensor(y, device=device).float())
            if not loss.isfinite():
                raise FloatingPointError(f"Non-finite loss at epoch {epoch}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0 if ds.rotating else 1.0)
            opt.step()
        val = predict(model, graph, prepared, ds.split["validation_links"],
                      len(ds.sources) if ds.rotating else 32)
        auc = classification(ds.split["validation_labels"], val, raw_scores=ds.rotating)["AUROC"]
        scheduler.step(auc)
        if auc > best + (1e-4 if ds.rotating else 0):
            best, best_epoch = auc, epoch
            torch.save(model.state_dict(), directory / "best.pt")
        if auc > ref + 1e-4:
            ref, stale = auc, 0
        else:
            stale += 1
        if epoch >= c["min_epochs"] and stale >= c["patience"]:
            break
    model.load_state_dict(torch.load(directory / "best.pt", weights_only=True, map_location=device))
    result, _ = score_fold(model, ds, graph, prepared)
    result.update(dataset=c["dataset"], fold=fold, config=c, seed=seed, best_epoch=best_epoch,
                  epochs_run=epoch)
    save_json(directory / "result.json", result)
    return result
