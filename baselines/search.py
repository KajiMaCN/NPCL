"""Deterministic fold-1 search space and validation-only selection."""

import itertools
import json
import math
from pathlib import Path
import random

ROOT = Path(__file__).resolve().parents[1]
DATASETS = ("PrimeKG", "CTD", "OpenTargets", "NoncoRNA")
METHODS = ("flock26", "hyper26", "dshn26", "dsnn26", "epignn25", "cusp25", "shr25",
           "biopathnet", "npcl")


def configurations(method, dataset):
    if method not in METHODS or dataset not in DATASETS:
        raise ValueError("Unknown method or dataset")
    defaults = json.loads((ROOT / "configs" / f"{dataset}.json").read_text())
    factors, widths = (.25, .5, 1., 2., 4.), (32, 48, 64)
    if method == "npcl":
        base = (1., defaults["hidden_dim"], defaults["communication_rank"])
        grid = list(itertools.product(factors, widths, (8, 16, 32)))
    else:
        path = method == "biopathnet"
        base = (1., 32 if path else 64, 6 if path else 3, .1)
        grid = list(itertools.product(factors, widths, (4, 6, 8) if path else (2, 3, 4),
                                      (0., .1, .2) if method == "shr25" else (.1,)))
    grid.remove(base)
    random.Random(42).shuffle(grid)
    configs = []
    for factor, width, param, *drop in [base, *grid[:29]]:
        if method == "npcl":
            c = dict(defaults, model=method, lr=defaults["lr"] * factor,
                     hidden_dim=width, communication_rank=param)
        else:
            path = method == "biopathnet"
            c = {key: defaults[key] for key in ("dataset", "epochs", "min_epochs", "patience", "seed")}
            c.update(model=method, lr=factor * (defaults["lr"] if path else .0008),
                     weight_decay=defaults["weight_decay"] if path else .0001, width=width, depth=param)
            if not path:
                c["dropout"] = drop[0]
        configs.append(c)
    return configs


def winner(validation):
    if set(validation) != set(range(30)) or not all(math.isfinite(v) for v in validation.values()):
        raise ValueError("Selection requires all 30 finite fold-1 validation AUROCs")
    return max(validation, key=lambda t: (validation[t], -t))


def selected(method, dataset):
    return json.loads(Path(__file__).with_name("selected_trials.json").read_text())[method][dataset]
