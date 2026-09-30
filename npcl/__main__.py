"""Run the main NPCL training, validation and test experiment."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .engine import save_json, train


def summarize(root, dataset, output):
    results = []
    for fold in range(1, 6):
        file = Path(root) / dataset / f"fold{fold}" / "result.json"
        if not file.exists():
            raise FileNotFoundError(
                f"Missing fold {fold}: {file}; partial results are not a five-fold summary"
            )
        results.append(json.loads(file.read_text()))
    if any(r["config"] != results[0]["config"] for r in results[1:]):
        raise ValueError("Cannot aggregate folds with different configurations")
    metrics = ("AUROC", "AP", "MCC", "MRR", "Hits10")
    stats = {
        m: {
            "mean": float(np.mean([r["test"][m] for r in results])),
            "std": float(np.std([r["test"][m] for r in results], ddof=0)),
        }
        for m in metrics
    }
    summary = dict(
        dataset=dataset, folds=5, seed=results[0]["seed"], std_ddof=0, test=stats
    )
    if output:
        save_json(output, summary)
    print(
        "| Dataset | " + " | ".join(metrics) + " |\n|---|" + "|".join(["---"] * 5) + "|"
    )
    print(
        "| "
        + dataset
        + " | "
        + " | ".join(
            f"{100 * stats[m]['mean']:.2f} ± {100 * stats[m]['std']:.2f}"
            for m in metrics
        )
        + " |"
    )
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset",
        required=True,
        choices=["PrimeKG", "CTD", "OpenTargets", "NoncoRNA"],
    )
    parser.add_argument(
        "--fold", default="all", choices=["all", "1", "2", "3", "4", "5"]
    )
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, default=Path("runs"))
    args = parser.parse_args()
    torch.set_num_threads(4)
    config_path = (
        Path(__file__).resolve().parent.parent / "configs" / f"{args.dataset}.json"
    )
    config = json.loads(config_path.read_text())
    for fold in range(1, 6) if args.fold == "all" else [int(args.fold)]:
        result = train(config, args.data_root, args.output, fold, args.device)
        print(json.dumps(result["test"], indent=2))
    if args.fold == "all":
        summarize(
            args.output, args.dataset, args.output / args.dataset / "summary.json"
        )


if __name__ == "__main__":
    main()
