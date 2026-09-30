"""Fold-local NoncoRNA supervision and degree-matched classification pairs."""

from __future__ import annotations
import numpy as np


def matched_negatives(
    positives: np.ndarray,
    known: set[tuple[int, int]],
    num_drug: int,
    target_degree: np.ndarray,
    seed: int,
    forbidden: set[tuple[int, int]] | None = None,
) -> np.ndarray:
    """Match every positive by source and nearest training target degree."""

    rng = np.random.default_rng(seed)
    forbidden = forbidden or set()
    used: set[tuple[int, int]] = set()
    output = []
    for source, positive_target in positives[rng.permutation(len(positives))]:
        candidates = np.asarray(
            [
                target
                for target in range(num_drug)
                if (int(source), target) not in known
                and (int(source), target) not in forbidden
                and (int(source), target) not in used
            ],
            dtype=np.int64,
        )
        if candidates.size == 0:
            candidates = np.asarray(
                [
                    target
                    for target in range(num_drug)
                    if (int(source), target) not in known
                    and (int(source), target) not in forbidden
                ],
                dtype=np.int64,
            )
        distance = np.abs(
            target_degree[candidates] - target_degree[int(positive_target)]
        )
        nearest = candidates[distance == distance.min()]
        selected = int(rng.choice(nearest))
        pair = (int(source), selected)
        used.add(pair)
        output.append(pair)
    return np.asarray(output, dtype=np.int64)


def make_classification_pairs(
    positives: np.ndarray,
    known: set[tuple[int, int]],
    num_drug: int,
    target_degree: np.ndarray,
    seed: int,
    forbidden: set[tuple[int, int]] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    negatives = matched_negatives(
        positives, known, num_drug, target_degree, seed, forbidden=forbidden
    )
    links = np.concatenate((positives, negatives), axis=0)
    labels = np.concatenate(
        (
            np.ones(len(positives), dtype=np.float32),
            np.zeros(len(negatives), dtype=np.float32),
        )
    )
    rng = np.random.default_rng(seed + 1009)
    order = rng.permutation(len(links))
    return links[order], labels[order]
