"""The label-shuffle sanity check: a probe that fits permuted labels as well as the real ones measures its own capacity."""

from __future__ import annotations

import numpy as np

from tealeaves.core.contracts import FrozenModel


class ShuffleSanity(FrozenModel):
    n_shuffle: int
    mean: float
    max: float
    reached: tuple[int, ...]  # layers where some shuffle scored at or above the trained model
    reach: tuple[int, ...]  # per layer, how many shuffles did: a per-layer reading voids only a credited layer
    passed: bool


def shuffle_sanity(trained: np.ndarray, shuffles: np.ndarray, tolerance: float, *, chance: float) -> ShuffleSanity:
    """Phase 0's rule: PASS iff every shuffle is below the trained model at every layer and the shuffles average chance
    (1/k for k balanced classes, passed in: no default, as an assumed 0.5 failed every 20-class task) within the
    tolerance. `shuffles` is (n, layers)."""
    if shuffles.ndim != 2 or shuffles.shape[1] != len(trained):
        raise ValueError(f"shuffles {shuffles.shape} do not match {len(trained)} layers")
    if not len(shuffles) or not (np.isfinite(trained).all() and np.isfinite(shuffles).all()):
        raise ValueError("the sanity check needs at least one shuffle and finite accuracies "
                         "(a NaN would pass every comparison)")
    if not 0 < chance < 1:
        raise ValueError(f"chance must be 1/k for k >= 2 balanced classes, got {chance}")
    reach = tuple(int(c) for c in (shuffles >= trained).sum(0))
    reached = tuple(layer for layer, c in enumerate(reach) if c)
    mean = float(shuffles.mean())
    return ShuffleSanity(n_shuffle=len(shuffles), mean=mean, max=float(shuffles.max()), reached=reached,
                         reach=reach, passed=not reached and abs(mean - chance) <= tolerance)
