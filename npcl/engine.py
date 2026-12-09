"""Main-experiment training, validation selection and test evaluation."""

import json
import random
import time
from pathlib import Path

import numpy as np
import torch

from .data import Dataset, pair_set
from .metrics import classification, filtered_ranks, select_threshold
from .model import NPCL
from .protocol import make_classification_pairs


MODEL_KEYS = ("hidden_dim", "communication_rank", "dropout", "attribute_rank")


def make_model(dataset, config, device):
    kwargs = {k: config[k] for k in MODEL_KEYS if k in config}
    if dataset.rotating:
        kwargs["type_widths"] = (640, 2057, 64)
    return NPCL(dataset.data["x"].shape[1], **kwargs).to(device)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


@torch.no_grad()
def predict(model, graph, prepared, links, batch_size=4):
    model.eval()
    context = model.encode_nodes(graph)
    output = np.empty(len(links), dtype=np.float32)
    sources = np.unique(links[:, 0])
    for start in range(0, len(sources), batch_size):
        selected = sources[start : start + batch_size]
        rows = np.flatnonzero(np.isin(links[:, 0], selected))
        output[rows] = (
            model.score_links(
                context,
                prepared,
                torch.as_tensor(selected, device=context.device),
                torch.as_tensor(links[rows], device=context.device),
            )
            .cpu()
            .numpy()
        )
    return output


def evaluate(model, dataset, graph, prepared, batch_size=4, *, ranking_batch_size=None):
    split = dataset.split
    val_logits = predict(model, graph, prepared, split["validation_links"], batch_size)
    threshold = select_threshold(
        split["validation_labels"], val_logits, prefer_low=dataset.rotating
    )
    test_logits = predict(model, graph, prepared, split["test_links"], batch_size)
    result = {
        "validation": classification(
            split["validation_labels"], val_logits, threshold, dataset.rotating
        ),
        "test": classification(
            split["test_labels"], test_logits, threshold, dataset.rotating
        ),
        "threshold": threshold,
    }
    parts, ys = [], []
    known = dataset.known
    test_known = pair_set(split["test_positive"])
    for source in np.unique(split["test_positive"][:, 0]):
        candidates = [
            (source, t)
            for t in dataset.targets
            if (source, t) not in known or (source, t) in test_known
        ]
        parts.extend(candidates)
        ys.extend([int(p in test_known) for p in candidates])
    links = np.asarray(parts, dtype=np.int64).reshape(-1, 2)
    labels = np.asarray(ys, dtype=np.int64)
    scores = predict(model, graph, prepared, links, ranking_batch_size or batch_size)
    reciprocal, hits = [], []
    for source in np.unique(links[:, 0]):
        mask = links[:, 0] == source
        rr, h = filtered_ranks(scores[mask], labels[mask])
        reciprocal.extend(rr)
        hits.extend(h)
    result["test"].update(MRR=float(np.mean(reciprocal)), Hits10=float(np.mean(hits)))
    predictions = dict(
        validation_logits=val_logits,
        test_logits=test_logits,
        ranking_links=links,
        ranking_labels=labels,
        ranking_logits=scores,
    )
    return result, predictions


def save_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def train(config, data_root, output_root, fold, device="cpu"):
    ds = Dataset(Path(data_root) / config["dataset"], fold)
    if (
        config["epochs"] < 1
        or (not ds.rotating and config["source_batch_size"] < 1)
        or config["eval_source_batch_size"] < 1
    ):
        raise ValueError("Epoch and batch sizes must be positive")
    directory = Path(output_root) / config["dataset"] / f"fold{fold}"
    directory.mkdir(parents=True, exist_ok=False)
    seed = config["seed"] + (fold - 1 if ds.rotating else 0)
    set_seed(seed)
    model = make_model(ds, config, device)
    graph = ds.graph(ds.split["train_positive"], device)
    prepared = model.prepare_graph(graph)
    rotations = []
    if ds.rotating:
        for rotation in range(4):
            structure = ds.split["train_positive"][ds.split["assignment"] != rotation]
            g = ds.graph(structure, device)
            rotations.append((g, model.prepare_graph(g)))
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config["lr"], weight_decay=config["weight_decay"]
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=8, min_lr=1e-6
    )
    best, best_ref, stale, best_epoch = -float("inf"), -float("inf"), 0, 0
    state = None
    start = time.perf_counter()
    save_json(directory / "config.json", config)
    for epoch in range(1, config["epochs"] + 1):
        model.train()
        positives = ds.split["train_positive"]
        training_graph, training_prepared = graph, prepared
        if ds.rotating:
            rotation = (epoch - 1) % 4
            positives = positives[ds.split["assignment"] == rotation]
            structure = ds.split["train_positive"][ds.split["assignment"] != rotation]
            offset = int(ds.targets[0])
            nt = len(ds.targets)

            def local(p):
                p = p.copy()
                p[:, 1] -= offset
                return p

            anchors, anchor_y = make_classification_pairs(
                local(positives),
                pair_set(local(ds.data["positive"])),
                nt,
                np.bincount(local(structure)[:, 1], minlength=nt).astype(np.float32),
                config["seed"] + (fold - 1) * 10000 + epoch,
                pair_set(local(np.asarray(list(ds.heldout), np.int64))),
            )
            anchors[:, 1] += offset
            training_graph, training_prepared = rotations[rotation]
        else:
            anchors, anchor_y = ds.split["train_links"], ds.split["train_labels"]
        sources = np.unique(positives[:, 0])
        if not len(sources):
            raise ValueError("No supervised sources in this rotation")
        if not ds.rotating:
            np.random.default_rng(config["seed"] * 1000 + epoch).shuffle(sources)
        # NoncoRNA uses one full-source update per rotation, matching its archived protocol.
        batch = len(sources) if ds.rotating else config["source_batch_size"]
        losses = []
        for begin in range(0, len(sources), batch):
            selected = np.sort(sources[begin : begin + batch])
            links, labels = ds.candidates(positives, selected)
            mask = np.isin(anchors[:, 0], selected)
            lookup = {tuple(p): i for i, p in enumerate(links.tolist())}
            anchor_index = torch.tensor(
                [lookup[tuple(p)] for p in anchors[mask].tolist()], device=device
            )
            link_tensor = torch.as_tensor(links, device=device)
            optimizer.zero_grad(set_to_none=True)
            logits = model.score_links(
                model.encode_nodes(training_graph),
                training_prepared,
                torch.as_tensor(selected, device=device),
                link_tensor,
            )
            loss = model.candidate_training_loss(
                logits,
                torch.as_tensor(labels, device=device),
                link_tensor,
                logits[anchor_index],
                torch.as_tensor(anchor_y[mask], device=device),
            )
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite loss at epoch {epoch}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), 5.0 if ds.rotating else 1.0
            )
            optimizer.step()
            losses.append(float(loss.detach()))
        validation_logits = predict(
            model,
            graph,
            prepared,
            ds.split["validation_links"],
            config["eval_source_batch_size"],
        )
        value = classification(
            ds.split["validation_labels"], validation_logits, raw_scores=ds.rotating
        )["AUROC"]
        scheduler.step(value)
        improved = value > best + (1e-4 if ds.rotating else 0.0)
        if improved:
            best = value
            best_epoch = epoch
            state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            torch.save(
                {
                    "format_version": 1,
                    "model_state": state,
                    "config": config,
                    "fold": fold,
                    "hashes": ds.hashes,
                    "best_epoch": best_epoch,
                    "validation_AUROC": best,
                },
                directory / "best.pt",
            )
        if value > best_ref + 1e-4:
            best_ref = value
            stale = 0
        else:
            stale += 1
        row = dict(
            epoch=epoch,
            loss=float(np.mean(losses)),
            validation_AUROC=value,
            best_epoch=best_epoch,
            learning_rate=optimizer.param_groups[0]["lr"],
            elapsed_seconds=time.perf_counter() - start,
        )
        with (directory / "history.jsonl").open("a") as handle:
            handle.write(json.dumps(row) + "\n")
        print(
            f"{config['dataset']} fold{fold} epoch{epoch}: loss={row['loss']:.5f} val_AUROC={value:.5f} best={best_epoch}",
            flush=True,
        )
        if (
            config["patience"] > 0
            and epoch >= config["min_epochs"]
            and stale >= config["patience"]
        ):
            break
    model.load_state_dict(state)
    result, predictions = evaluate(
        model, ds, graph, prepared, config["eval_source_batch_size"]
    )
    result.update(
        dataset=config["dataset"],
        fold=fold,
        seed=config["seed"],
        config=config,
        hashes=ds.hashes,
        best_epoch=best_epoch,
        epochs_run=epoch,
        elapsed_seconds=time.perf_counter() - start,
    )
    save_json(directory / "result.json", result)
    np.savez_compressed(directory / "predictions.npz", **predictions)
    return result
