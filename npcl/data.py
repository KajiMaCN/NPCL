"""Portable, preprocessed attributes and fold-local association graphs."""

from dataclasses import dataclass
from pathlib import Path
import hashlib

import numpy as np
import torch


def fingerprint(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def pair_set(pairs):
    return set(map(tuple, np.asarray(pairs).tolist()))


@dataclass
class Graph:
    x: torch.Tensor
    node_type: torch.Tensor
    edge_index: torch.Tensor
    edge_type: torch.Tensor


class Dataset:
    def __init__(self, directory, fold):
        self.directory = Path(directory)
        self.data_path = self.directory / "data.npz"
        self.split_path = self.directory / f"fold{fold}.npz"
        with np.load(self.data_path, allow_pickle=False) as archive:
            self.data = {k: archive[k] for k in archive.files}
        with np.load(self.split_path, allow_pickle=False) as archive:
            self.split = {k: archive[k] for k in archive.files}
        self.rotating = "evidence" in self.data
        self.sources = np.flatnonzero(self.data["node_type"] == 0)
        self.targets = np.flatnonzero(self.data["node_type"] == 1)
        self.known = pair_set(self.data["positive"])
        self.heldout = pair_set(
            np.concatenate([self.split[k + "_links"] for k in ("validation", "test")])
        )
        self.safe_negatives = {
            int(s): np.asarray(
                [
                    (s, t)
                    for t in self.targets
                    if (s, t) not in self.known and (s, t) not in self.heldout
                ],
                dtype=np.int64,
            ).reshape(-1, 2)
            for s in self.sources
        }
        self.hashes = {
            "data": fingerprint(self.data_path),
            "split": fingerprint(self.split_path),
        }
        self.validate()

    def validate(self):
        if not np.isfinite(self.data["x"]).all():
            raise ValueError("Non-finite node features")
        positives = [
            pair_set(self.split[k + "_positive"])
            for k in ("train", "validation", "test")
        ]
        if any(positives[i] & positives[j] for i, j in ((0, 1), (0, 2), (1, 2))):
            raise ValueError("Positive folds overlap")
        if set.union(*positives) != self.known:
            raise ValueError("Fold positives do not cover the recorded associations")
        for split in ("validation", "test"):
            links, labels = self.split[split + "_links"], self.split[split + "_labels"]
            if pair_set(links[labels == 0]) & self.known:
                raise ValueError("Known positive was sampled as negative")

    def graph(self, structure, device="cpu"):
        left, right = self.data.get("support_left"), self.data.get("support_right")
        if self.rotating:
            allowed = pair_set(structure)
            evidence = self.data["evidence"]
            evidence = evidence[[tuple(row[:2]) in allowed for row in evidence]]

            # Preserve the input order of unique memberships.
            def unique(rows):
                return np.asarray(
                    list(dict.fromkeys(map(tuple, rows.tolist()))), dtype=np.int64
                ).reshape(-1, 2)

            left, right = unique(evidence[:, [0, 2]]), unique(evidence[:, [1, 2]])
        edges, types = [], []
        for rel, pairs in ((0, structure), (2, left), (4, right)):
            edges.extend((pairs, pairs[:, ::-1]))
            types.extend((np.full(len(pairs), rel), np.full(len(pairs), rel + 1)))
        return Graph(
            torch.as_tensor(self.data["x"], device=device),
            torch.as_tensor(self.data["node_type"], device=device),
            torch.tensor(np.concatenate(edges).T, dtype=torch.long, device=device),
            torch.tensor(np.concatenate(types), dtype=torch.long, device=device),
        )

    def candidates(self, positives, sources):
        parts, labels = [], []
        for source in sources:
            p = positives[positives[:, 0] == source]
            n = self.safe_negatives[int(source)]
            parts.extend((p, n))
            labels.extend((np.ones(len(p)), np.zeros(len(n))))
        return np.concatenate(parts), np.concatenate(labels).astype(np.float32)
