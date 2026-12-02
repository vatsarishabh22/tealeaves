"""What a claim is about: texts and their labels, drawn the same way for the trained model and every null."""

from __future__ import annotations

from abc import ABC, abstractmethod
from enum import StrEnum
from typing import ClassVar

import numpy as np
from datasets import load_dataset

from tealeaves.adapters.revisions import Revisions
from tealeaves.core.plugin import Plugin


class TaskKind(StrEnum):
    IMDB_SENTIMENT = "imdb_sentiment"


class Split(StrEnum):
    """Whole splits only: a sliced name (`test[:50%]`) would reach the test reviews past the holdout rule."""

    TRAIN = "train"
    TEST = "test"


class Task(Plugin, ABC):
    @abstractmethod
    def texts(self, n: int, seed: int, split: Split, offset: int) -> tuple[list[str], np.ndarray]:
        """n balanced texts and their 0/1 labels."""


class ImdbSentiment(Task, key=TaskKind.IMDB_SENTIMENT):
    """Per class, positions [offset, offset + n/2) of one shuffle; IMDb repeats some texts, so still de-duplicate.
    Phase 0 read the first `spent` test reviews per class at seed 0: the test split is served at seed 0 only, counted
    from the first review whose text was never read (84 later copies dropped)."""

    spent: ClassVar[int] = 8000

    def texts(self, n: int, seed: int, split: Split, offset: int) -> tuple[list[str], np.ndarray]:
        split = Split(split)
        if n <= 0 or n % 2:
            raise ValueError(f"n must be a positive even number (half per class), got {n}")
        if split is Split.TEST and seed != 0:  # another shuffle would bring the spent reviews back
            raise ValueError(f"the test split is served at seed 0 only, got seed {seed}")
        pin = Revisions.dataset("stanfordnlp/imdb")
        ds = load_dataset("stanfordnlp/imdb", split=split, revision=pin)
        served = {f["filename"] for f in ds.cache_files}
        if not served or any(f"/{pin}/" not in f for f in served):  # offline, datasets serves the newest cached copy
            raise ValueError(f"stanfordnlp/imdb served from {sorted(served)}, not the pinned commit {pin}")
        ds = ds.shuffle(seed=seed)
        classes = [list(ds.filter(lambda r, c=c: r["label"] == c)["text"]) for c in (1, 0)]
        if split is Split.TEST:
            read = {t for rows in classes for t in rows[: self.spent]}
            classes = [[t for t in rows[self.spent :] if t not in read] for rows in classes]
        for label, rows in zip((1, 0), classes, strict=True):
            if offset < 0 or offset + n // 2 > len(rows):
                raise ValueError(f"class {label} of {split} has {len(rows)} reviews; offset {offset} + {n // 2} does not fit")
        pos, neg = (rows[offset : offset + n // 2] for rows in classes)
        return pos + neg, np.array([1] * (n // 2) + [0] * (n // 2))
