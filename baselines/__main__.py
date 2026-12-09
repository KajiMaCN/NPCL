"""Run one baseline, replay a checkpoint, or reproduce the fold-1 search."""

import argparse
import json
import math
from pathlib import Path

from .search import DATASETS, METHODS, ROOT, configurations, selected, winner


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("plan", "train", "evaluate", "search"))
    parser.add_argument("--method", required=True, choices=METHODS)
    parser.add_argument("--dataset", required=True, choices=DATASETS)
    parser.add_argument("--trial", help="0–29, or 'selected' for the archived validation winner")
    parser.add_argument("--fold", choices=("1", "2", "3", "4", "5", "all"))
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--data-root", type=Path, default=ROOT / "data")
    parser.add_argument("--output", type=Path, default=Path("runs/baselines"))
    parser.add_argument("--checkpoint", type=Path, help="Local weights for evaluate only")
    args = parser.parse_args()
    configs = configurations(args.method, args.dataset)
    if args.action in ("plan", "search") and (args.trial or args.fold or args.checkpoint):
        parser.error("plan/search manage their own trial and fold sequence")
    if (args.action == "evaluate") != (args.checkpoint is not None):
        parser.error("only evaluate takes --checkpoint, and requires it")
    if args.action == "plan":
        print(json.dumps(dict(enumerate(configs)), indent=2))
        return
    from .experiment import replay, train
    from npcl.engine import save_json
    from npcl.__main__ import summarize
    import torch
    torch.set_num_threads(2)

    run_root = args.output / args.method

    def run(t, fold):
        root = run_root / f"trial{t:02d}"
        directory = root / args.dataset
        directory.mkdir(parents=True, exist_ok=True)
        # Retain the input fingerprints; a different data directory must not silently
        # reuse a result from an older search in the same output directory.
        from npcl.data import fingerprint
        data = args.data_root / args.dataset
        spec = dict(config=configs[t], fold=fold, data=fingerprint(data / "data.npz"),
                    split=fingerprint(data / f"fold{fold}.npz"))
        manifest = directory / f"request_fold{fold}.json"
        result = directory / f"fold{fold}" / "result.json"
        if manifest.exists():
            if json.loads(manifest.read_text()) != spec:
                raise ValueError(f"Configuration or data changed at {manifest}; use a new --output")
            if result.exists():
                return json.loads(result.read_text())
        elif result.parent.exists():
            raise ValueError(f"Unverified existing fold at {result.parent}; use a new --output")
        save_json(manifest, spec)
        if result.parent.exists():
            raise ValueError(f"Incomplete fold at {result.parent}; move it aside before restarting")
        return train(configs[t], args.data_root, root, fold, args.device)

    def aggregate(t):
        directory = run_root / f"trial{t:02d}"
        return summarize(directory, args.dataset, directory / args.dataset / "summary.json")

    if args.action == "search":
        validation = {t: run(t, 1)["validation"]["AUROC"] for t in range(30)}
        t = winner(validation)
        print(f"Selected trial {t} on fold-1 validation AUROC", flush=True)
        save_json(run_root / f"{args.dataset}_winner.json",
                  dict(trial=t, config=configs[t], fold1_validation_AUROC=validation[t]))
        for fold in range(2, 6):
            run(t, fold)
        aggregate(t)
        return
    try:
        t = selected(args.method, args.dataset) if args.trial == "selected" else int(args.trial or 0)
    except ValueError:
        parser.error("--trial must be 0–29 or selected")
    if not 0 <= t < len(configs):
        parser.error("--trial must be 0–29 or selected")
    if args.action == "evaluate":
        if args.method == "npcl" or args.fold == "all":
            parser.error("evaluate expects one baseline checkpoint and one fold")
        fold = int(args.fold or 1)
        result = replay(configs[t], args.data_root, fold, args.device, args.checkpoint)
        print(json.dumps(result, indent=2, allow_nan=False))
        return
    for fold in (range(1, 6) if args.fold == "all" else [int(args.fold or 1)]):
        result = run(t, fold)
        if not all(math.isfinite(v) for v in result["test"].values()):
            raise ValueError("Nonfinite test metrics")
        print(json.dumps({"test": result["test"]}, indent=2, allow_nan=False))
    if args.fold == "all":
        aggregate(t)


if __name__ == "__main__":
    main()
