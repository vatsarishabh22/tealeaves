"""How a layer is read: a probe fit on one set of texts, graded per text on another."""

from __future__ import annotations

from abc import ABC, abstractmethod
from enum import StrEnum
from typing import Generic, TypeVar

import numpy as np
from pydantic import Field
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from tealeaves.core.contracts import FrozenModel
from tealeaves.core.plugin import Plugin

S = TypeVar("S", bound=FrozenModel)


class ProbeKind(StrEnum):
    LINEAR = "linear"


class Probe(Plugin, ABC, Generic[S]):
    """Each kind names its own settings model, so no probe takes a knob that belongs to another."""

    @abstractmethod
    def correct(self, train_x: np.ndarray, train_y: np.ndarray, eval_x: np.ndarray, eval_y: np.ndarray,
                settings: S) -> np.ndarray:
        """Per-text correctness (layers, n_eval): one probe per layer."""


class LinearSettings(FrozenModel):
    C: float = Field(gt=0)
    scaler: bool


class LinearProbe(Probe[LinearSettings], key=ProbeKind.LINEAR):
    def correct(self, train_x: np.ndarray, train_y: np.ndarray, eval_x: np.ndarray, eval_y: np.ndarray,
                settings: LinearSettings) -> np.ndarray:
        for name, x, y in (("train", train_x, train_y), ("eval", eval_x, eval_y)):
            if np.shape(y) != (x.shape[1],):  # a wrong-length label array would broadcast into silent nonsense
                raise ValueError(f"{name}_y has shape {np.shape(y)}, expected ({x.shape[1]},) for {name}_x {x.shape}")
        probe = make_pipeline(*([StandardScaler()] if settings.scaler else []),
                              LogisticRegression(C=settings.C, max_iter=2000))
        return np.array([probe.fit(t, train_y).predict(e) == eval_y for t, e in zip(train_x, eval_x, strict=True)])
