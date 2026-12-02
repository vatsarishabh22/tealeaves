"""Test B: does a layer beat the reference layer by more than the margin (baselined probing)."""

from __future__ import annotations

from typing import ClassVar

import numpy as np

from tealeaves.core.contracts import FrozenModel
from tealeaves.core.null_tests import BenjaminiHochberg


class GainEstimate(FrozenModel):
    """Per layer; p-values BH-corrected across the non-reference layers, 1.0 at the reference layer."""

    chunk: ClassVar[int] = 1000  # resamples per draw: the same draws as one call, without an (n_boot, n_texts) array

    gain: tuple[float, ...]
    ci_low: tuple[float, ...]
    ci_high: tuple[float, ...]
    p_above: tuple[float, ...]
    p_below: tuple[float, ...]

    @classmethod
    def bootstrap(cls, correct: np.ndarray, margin: float, reference_layer: int, n_boot: int, seed: int) -> GainEstimate:
        """Paired bootstrap over texts. p_above tests gain <= margin, p_below tests gain >= margin."""
        diff = correct.astype(float) - correct[reference_layer].astype(float)
        rng, n_texts = np.random.default_rng(seed), diff.shape[1]
        draws = []
        for start in range(0, n_boot, cls.chunk):
            idx = rng.integers(0, n_texts, size=(min(cls.chunk, n_boot - start), n_texts))
            draws.append(np.stack([d[idx].mean(1) for d in diff]))
        boot = np.concatenate(draws, axis=1)
        others = [l for l in range(len(diff)) if l != reference_layer]
        p_above, p_below = np.ones(len(diff)), np.ones(len(diff))
        p_above[others] = BenjaminiHochberg.adjust(((1 + (boot <= margin + BenjaminiHochberg.flat).sum(1)) / (n_boot + 1))[others])
        p_below[others] = BenjaminiHochberg.adjust(((1 + (boot >= margin - BenjaminiHochberg.flat).sum(1)) / (n_boot + 1))[others])
        return cls(gain=tuple(diff.mean(1)), ci_low=tuple(np.percentile(boot, 2.5, axis=1)),
                   ci_high=tuple(np.percentile(boot, 97.5, axis=1)), p_above=tuple(p_above), p_below=tuple(p_below))
