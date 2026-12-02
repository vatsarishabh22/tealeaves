"""Test A: does the trained model beat the null models at each layer, corrected across layers."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import ClassVar

import numpy as np

from tealeaves.core.contracts import NullTestKind
from tealeaves.core.plugin import Plugin


class NullTest(Plugin, ABC):
    flat: ClassVar[float] = 1e-9  # float rounding: a spread below it is no spread, a gap below it is a tie

    @abstractmethod
    def p_values(self, trained: np.ndarray, null: np.ndarray) -> np.ndarray:
        """Per-layer p-values, already corrected across layers; floor 1/(B+1)."""


class MaxT(NullTest, key=NullTestKind.MAX_T):
    """Westfall-Young single-step max-T (FWER). Unlike BH, a lone true layer can reach the floor 1/(B+1)."""

    def p_values(self, trained: np.ndarray, null: np.ndarray) -> np.ndarray:
        b, layers = null.shape
        varies = null.std(0) > self.flat
        above = trained > null.max(0) + self.flat  # nulls all equal (layer 0, blocks null): p 1 only if not beaten
        z_obs = np.where(varies, (trained - null.mean(0)) / np.where(varies, null.std(0, ddof=1), 1.0),
                         np.where(above, np.inf, -np.inf))
        z_null = np.empty((b, layers))
        for k in range(b):  # leave-one-out; an odd null among equal ones has no spread to be measured against
            rest = np.delete(null, k, 0)
            rest_varies = rest.std(0) > self.flat
            z_null[k] = np.where(varies & rest_varies,
                                 (null[k] - rest.mean(0)) / np.where(rest_varies, rest.std(0, ddof=1), 1.0), -np.inf)
        z_max = z_null.max(1)
        return np.array([(1 + (z_max >= z_obs[l]).sum()) / (b + 1) if varies[l] or above[l] else 1.0
                         for l in range(layers)])


class BenjaminiHochberg(NullTest, key=NullTestKind.BH):
    """Per-layer MC p, BH across layers (FDR). Kept for comparison: at B=100 and 13 layers a lone layer cannot pass."""

    def p_values(self, trained: np.ndarray, null: np.ndarray) -> np.ndarray:
        return self.adjust(np.array([self.mc_p(trained[l], null[:, l]) for l in range(len(trained))]))

    @staticmethod
    def mc_p(observed: float, null: np.ndarray) -> float:
        """Monte-Carlo p with the +1 correction (Phipson & Smyth 2010); a tie, rounding included, counts against the claim."""
        return (1 + int((null >= observed - NullTest.flat).sum())) / (len(null) + 1)

    @staticmethod
    def adjust(p: np.ndarray) -> np.ndarray:
        """Benjamini-Hochberg adjusted p-values; test B reuses it across layers."""
        n = len(p)
        order = np.argsort(p)
        adjusted = np.minimum.accumulate((p[order] * n / np.arange(1, n + 1))[::-1])[::-1].clip(max=1.0)
        out = np.empty(n)
        out[order] = adjusted
        return out
