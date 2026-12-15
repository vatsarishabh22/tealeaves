"""Typed boundaries of the verdict core: what goes in, the rules, what comes out."""

from __future__ import annotations

import json
from enum import StrEnum
from importlib.resources import files
from typing import Annotated

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator


class FrozenModel(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class NullTestKind(StrEnum):
    MAX_T = "max_t"
    BH = "bh"


class Verdict(StrEnum):
    """Checked in this order; the first that applies wins."""

    REFERENCE = "reference"
    UNDERPOWERED = "UNDERPOWERED"
    DEAD_SALMON = "DEAD SALMON"
    ADDS = "ADDS"
    NO_MEANINGFUL_GAIN = "NO MEANINGFUL GAIN"
    UNDETERMINED = "UNDETERMINED"


class Preregistration(FrozenModel):
    """The frozen rules of one study; no defaults, so every threshold comes from a file, never from code."""

    name: str
    alpha: float = Field(gt=0, lt=1)
    margin: float = Field(ge=0)
    reference_layer: int = Field(ge=0)
    n_boot: int = Field(gt=0)
    seed: int = Field(ge=0)
    null_test: NullTestKind
    n_null: int = Field(ge=3)  # B, read by the runner; >= 3 as ProbeScores needs; a floor >= alpha loads: UNDERPOWERED
    n_shuffle: int = Field(gt=0)  # label shuffles the sanity check reads
    shuffle_tolerance: float = Field(ge=0, lt=0.5)  # how far the shuffles' mean may sit from chance; 0.5 never fails

    @model_validator(mode="after")
    def _test_b_can_pass(self) -> Preregistration:
        if 1 / (self.n_boot + 1) >= self.alpha:
            raise ValueError(f"n_boot {self.n_boot}: bootstrap floor 1/(n_boot+1) is not below alpha {self.alpha}, "
                             "so test B could never pass")
        return self

    @classmethod
    def load(cls, name: str) -> Preregistration:
        path = files("tealeaves.preregistrations") / f"{name}.json"
        if not path.is_file():
            raise FileNotFoundError(f"no preregistration {name!r} in tealeaves/preregistrations")
        return cls.model_validate(json.loads(path.read_text()))


class ProbeScores(FrozenModel):
    """One claim's scores: B null models' accuracies per layer, and the trained model's per-text correctness.
    The trained accuracy is derived from the correctness, so tests A and B can never read two different numbers."""

    null: tuple[tuple[Annotated[float, Field(ge=0, le=1, allow_inf_nan=False)], ...], ...] = Field(min_length=3)
    correct: tuple[tuple[bool, ...], ...] = Field(min_length=2)
    conditional_correct: tuple[tuple[bool, ...], ...] | None = None

    @property
    def trained(self) -> np.ndarray:
        return np.array(self.correct, dtype=bool).mean(1)

    @classmethod
    def from_arrays(cls, null: np.ndarray, correct: np.ndarray,
                    conditional_correct: np.ndarray | None = None) -> ProbeScores:
        """For numpy callers: null (B, L) accuracies, correct and conditional_correct (L, n_texts) booleans.
        Values pass through as lists, so pydantic refuses a probability where a boolean belongs."""
        arrays = {"null": null, "correct": correct, "conditional_correct": conditional_correct}
        for name, array in arrays.items():
            if array is not None and np.ndim(array) != 2:
                raise ValueError(f"{name} must be 2-D, got shape {np.shape(array)}")
        return cls.model_validate({name: None if a is None else np.asarray(a).tolist() for name, a in arrays.items()})

    @model_validator(mode="after")
    def _same_shapes(self) -> ProbeScores:
        layers, texts = len(self.correct), len(self.correct[0])
        if any(len(row) != layers for row in self.null):
            raise ValueError(f"every null row needs {layers} layers, like correct")
        for name, matrix in (("correct", self.correct), ("conditional_correct", self.conditional_correct)):
            if matrix is None:
                continue
            if len(matrix) != layers:
                raise ValueError(f"{name} needs {layers} layers, has {len(matrix)}")
            if not texts or any(len(row) != texts for row in matrix):
                raise ValueError(f"{name} needs the same non-zero number of texts in every layer, as correct")
        return self


class LayerVerdict(FrozenModel):
    """One layer's result; every p travels with its floor, z and the count of nulls at or above it."""

    layer: int
    accuracy: float
    n_null: int
    p_floor: float
    z: float | None  # None when every null scores the same
    nulls_at_or_above: int
    p_null: float
    gain: float
    ci_low: float
    ci_high: float
    p_above: float
    p_below: float
    conditional_gain: float | None
    verdict: Verdict
