"""The label-shuffle sanity check: a probe that fits permuted labels as well as the real ones measures its own capacity."""

from __future__ import annotations

import numpy as np

from tealeaves.core.contracts import FrozenModel


class ShuffleSanity(FrozenModel):
    n_shuffle: int
    mean: float
    max: float
    reached: tuple[int, ...]  # layers where some shuffle scored at or above the trained model
    passed: bool


def shuffle_sanity(trained: np.ndarray, shuffles: np.ndarray, tolerance: float) -> ShuffleSanity:
    """Phase 0's rule: PASS iff every shuffle is below the trained model at every layer and the shuffles average chance
    (0.5: the tasks are balanced and binary) within the tolerance. `shuffles` is (n, layers)."""
    if shuffles.ndim != 2 or shuffles.shape[1] != len(trained):
        raise ValueError(f"shuffles {shuffles.shape} do not match {len(trained)} layers")
    if not len(shuffles) or not (np.isfinite(trained).all() and np.isfinite(shuffles).all()):
        raise ValueError("the sanity check needs at least one shuffle and finite accuracies "
                         "(a NaN would pass every comparison)")
    reached = tuple(int(layer) for layer in np.flatnonzero((shuffles >= trained).any(0)))
    mean = float(shuffles.mean())
    return ShuffleSanity(n_shuffle=len(shuffles), mean=mean, max=float(shuffles.max()), reached=reached,
                         passed=not reached and abs(mean - 0.5) <= tolerance)
