"""Null models: versions of the trained model that cannot know the claim's answer through training.
A null either replaces the model (`model`) or the labels (`labels`), never both."""

from __future__ import annotations

import json
from abc import ABC
from enum import StrEnum
from functools import cache
from importlib.resources import files
from typing import ClassVar

import numpy as np
import torch
from transformers import AutoConfig, AutoModel

from tealeaves.adapters.models import ModelAdapter
from tealeaves.adapters.revisions import Commit, Revisions
from tealeaves.core.contracts import FrozenModel
from tealeaves.core.plugin import Plugin


class NullKind(StrEnum):
    BLOCKS = "blocks"
    FULL = "full"
    LABEL_SHUFFLE = "label_shuffle"
    CHECKPOINT = "checkpoint"


class NullModel(Plugin, ABC):
    judged: ClassVar[bool] = True  # its rows are test A's nulls; False: read as a sanity check or a curve
    sanity: ClassVar[bool] = False  # the label-shuffle sanity check reads its rows

    def __init_subclass__(cls, key: object = None, **kwargs: object) -> None:
        if key is not None:  # a null that replaces nothing would be the trained model: every layer DEAD SALMON
            replaced = [m for m in ("model", "labels") if getattr(cls, m) is not getattr(NullModel, m)]
            if len(replaced) != 1:
                raise TypeError(f"{cls.__name__} must replace exactly one of model or labels, replaces {replaced}")
        super().__init_subclass__(key=key, **kwargs)

    def model(self, name: str, index: int) -> torch.nn.Module | None:
        """The index-th null model, or None when this null keeps the trained model (its features can be reused)."""
        return None

    def labels(self, labels: np.ndarray, index: int) -> np.ndarray:
        return labels

    def count(self, name: str) -> int | None:
        """How many nulls exist for this model; None when any number can be drawn."""
        return None

    @staticmethod
    def seed(index: int) -> int:
        """Every null is drawn by a non-negative index: torch would take -1 as a valid, different seed, numpy refuses it."""
        if index < 0:
            raise IndexError(f"null index must be >= 0, got {index}")
        return index

    @staticmethod
    def fresh(name: str, index: int) -> torch.nn.Module:
        """The model's own init, seeded by the index, in eval mode. Init is pinned to the CPU, so only the CPU generator
        is seeded, inside a fork: the caller's CPU, CUDA and MPS random streams are left as they were."""
        with torch.random.fork_rng(devices=[]), torch.device("cpu"):
            torch.default_generator.manual_seed(NullModel.seed(index))
            return AutoModel.from_config(AutoConfig.from_pretrained(name, revision=Revisions.model(name))).eval()


class FullReinit(NullModel, key=NullKind.FULL):
    """Every weight re-initialised."""

    def model(self, name: str, index: int) -> torch.nn.Module:
        return self.fresh(name, index)


class BlocksReinit(NullModel, key=NullKind.BLOCKS):
    """Transformer blocks re-initialised, pretrained embeddings kept: layer 0 equals the trained model's,
    checked on every build, since the gain test measures every layer against layer 0."""

    def model(self, name: str, index: int) -> torch.nn.Module:
        pretrained = ModelAdapter.load(name, Revisions.model(name))
        model = self.fresh(name, index)
        # word, position, type and their LayerNorm (BERT/RoBERTa embeddings.*, GPT-2 wte/wpe, Pythia embed_in)
        kept = {k: v for k, v in pretrained.state_dict().items() if "embed" in k or k.split(".")[0] in ("wte", "wpe")}
        if not kept or set(kept) - set(model.state_dict()):
            raise ValueError(f"{name}: no embedding weights to keep, or names differ from the fresh model")
        model.load_state_dict(kept, strict=False)
        with torch.no_grad(), torch.device("cpu"):  # where both models were built, whatever the caller's default
            probe = {"input_ids": torch.arange(1, 9).unsqueeze(0), "attention_mask": torch.ones(1, 8, dtype=torch.long)}
            ours, theirs = (m(**probe, output_hidden_states=True).hidden_states[0] for m in (model, pretrained))
        if not torch.allclose(ours.float(), theirs.float(), atol=1e-5):
            raise ValueError(f"{name}: layer 0 differs from the trained model's; an embedding module was re-initialised")
        return model


class LabelShuffle(NullModel, key=NullKind.LABEL_SHUFFLE):
    """The trained model with permuted labels: the probe's own capacity to fit noise."""

    judged, sanity = False, True

    def labels(self, labels: np.ndarray, index: int) -> np.ndarray:
        return np.random.default_rng(self.seed(index)).permutation(labels)


class CheckpointStep(FrozenModel):
    step: str
    repo: str
    revision: Commit


class CheckpointRow(FrozenModel):
    """One model's published checkpoints, early to late. `final_trained`: the last step is a fully trained model,
    kept for the Phase 0 curve but never served as a null."""

    final_trained: bool
    steps: tuple[CheckpointStep, ...]

    @property
    def nulls(self) -> tuple[CheckpointStep, ...]:
        return self.steps[:-1] if self.final_trained else self.steps


class EarlyCheckpoint(NullModel, key=NullKind.CHECKPOINT):
    """Checkpoints of a training run, early to late. For BERT they are MultiBERTs seed 0, a separate run of the same
    architecture, whose fully trained last step is not served. The later steps are partly trained and there are
    only 6 or 7, so the p-floor stays high: read the result as a training curve, not a verdict."""

    judged = False

    @staticmethod
    @cache
    def _rows() -> dict[str, CheckpointRow]:
        rows = json.loads((files("tealeaves.adapters") / "checkpoints.json").read_text())
        return {name: CheckpointRow.model_validate(row) for name, row in rows.items()}

    def row(self, name: str) -> CheckpointRow:
        if name not in self._rows():
            raise KeyError(f"{name} publishes no checkpoints; known: {sorted(self._rows())}")
        return self._rows()[name]

    def model(self, name: str, index: int) -> torch.nn.Module:
        nulls = self.row(name).nulls
        if not 0 <= index < len(nulls):  # a negative index would wrap to a late, more trained step
            raise IndexError(f"{name} has {len(nulls)} checkpoint nulls; index {index}")
        return ModelAdapter.load(nulls[index].repo, nulls[index].revision)

    def count(self, name: str) -> int:
        return len(self.row(name).nulls)
