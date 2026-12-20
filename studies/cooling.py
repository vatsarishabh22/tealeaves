"""Laptop cooling for the long study runs (Phase 1 gate, Phase 2 audit), shared so both rest the same way."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import torch
from transformers import BatchEncoding

from tealeaves.adapters.models import ModelAdapter


def cooled(conf: Path) -> None:
    """Laptop cooling for long runs: before each batch the model rests in proportion to the previous batch's time, at
    the "<run s> <pause s>" duty in `conf`, re-read every batch ("9 1" = 90% GPU, "10 0" = no rest). Timing only:
    the same batches are computed, so every row is unchanged. SIGSTOP from outside did not pause an MPS run here."""
    features = ModelAdapter.features

    def rested(self: ModelAdapter, model: torch.nn.Module, enc: BatchEncoding) -> np.ndarray:
        last: list[float] = []

        def rest(module: torch.nn.Module, args: tuple[object, ...], kwargs: dict[str, object]) -> None:
            if last:
                try:
                    run, pause = (float(x) for x in conf.read_text().split())
                    if not (run > 0 and 0 <= pause < float("inf")):
                        raise ValueError(conf)
                except (OSError, ValueError):  # no or broken duty file ("0 1", a negative pause): no rest
                    run, pause = 1.0, 0.0
                time.sleep((time.monotonic() - last[0]) * pause / run)
            last[:] = [time.monotonic()]

        handle = model.register_forward_pre_hook(rest, with_kwargs=True)
        try:
            return features(self, model, enc)
        finally:
            handle.remove()

    ModelAdapter.features = rested  # this study process only; the library is untouched
