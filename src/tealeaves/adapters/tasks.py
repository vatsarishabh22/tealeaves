"""What a claim is about: texts and their labels, drawn the same way for the trained model and every null."""

from __future__ import annotations

import re
from abc import ABC, abstractmethod
from enum import StrEnum
from typing import ClassVar

import numpy as np
from datasets import load_dataset

from tealeaves.adapters.revisions import Revisions
from tealeaves.core.plugin import Plugin


class TaskKind(StrEnum):
    IMDB_SENTIMENT = "imdb_sentiment"
    IMDB_CONTAINS_BAD = "imdb_contains_bad"
    IMDB_RANDOM_LABELS = "imdb_random_labels"


class Split(StrEnum):
    """Whole splits only: a sliced name (`test[:50%]`) would reach the test reviews past the holdout rule."""

    TRAIN = "train"
    TEST = "test"


class Task(Plugin, ABC):
    @abstractmethod
    def texts(self, n: int, seed: int, split: Split, offset: int) -> tuple[list[str], np.ndarray]:
        """n balanced texts and their 0/1 labels."""

    @staticmethod
    def reviews(split: Split, seed: int) -> list[tuple[str, int]]:
        """IMDb's (text, sentiment) rows in one shuffle, from the pinned commit only."""
        pin = Revisions.dataset("stanfordnlp/imdb")
        ds = load_dataset("stanfordnlp/imdb", split=split, revision=pin)
        served = {f["filename"] for f in ds.cache_files}
        if not served or any(f"/{pin}/" not in f for f in served):  # offline, datasets serves the newest cached copy
            raise ValueError(f"stanfordnlp/imdb served from {sorted(served)}, not the pinned commit {pin}")
        ds = ds.shuffle(seed=seed)
        return list(zip(ds["text"], ds["label"], strict=True))

    @staticmethod
    def window(classes: list[list[str]], n: int, offset: int, split: Split) -> tuple[list[str], np.ndarray]:
        """Per class (label 1, then 0), positions [offset, offset + n/2)."""
        if n <= 0 or n % 2:
            raise ValueError(f"n must be a positive even number (half per class), got {n}")
        for label, rows in zip((1, 0), classes, strict=True):
            if offset < 0 or offset + n // 2 > len(rows):
                raise ValueError(f"class {label} of {split} has {len(rows)} reviews; offset {offset} + {n // 2} does not fit")
        pos, neg = (rows[offset : offset + n // 2] for rows in classes)
        return pos + neg, np.array([1] * (n // 2) + [0] * (n // 2))

    @staticmethod
    def train_only(split: Split) -> Split:
        """A planted fake reads train reviews only: the test split is the holdout of later studies."""
        if Split(split) is not Split.TRAIN:
            raise ValueError(f"a planted fake reads the train split only, got {split}")
        return Split.TRAIN


class ImdbSentiment(Task, key=TaskKind.IMDB_SENTIMENT):
    """Per class, positions [offset, offset + n/2) of one shuffle; IMDb repeats some texts, so still de-duplicate.
    Phase 0 read the first `spent` test reviews per class at seed 0: the test split is served at seed 0 only, counted
    from the first review whose text was never read (84 later copies dropped)."""

    spent: ClassVar[int] = 8000

    def texts(self, n: int, seed: int, split: Split, offset: int) -> tuple[list[str], np.ndarray]:
        split = Split(split)
        if split is Split.TEST and seed != 0:  # another shuffle would bring the spent reviews back
            raise ValueError(f"the test split is served at seed 0 only, got seed {seed}")
        rows = self.reviews(split, seed)
        classes = [[t for t, label in rows if label == c] for c in (1, 0)]
        if split is Split.TEST:
            read = {t for texts in classes for t in texts[: self.spent]}
            classes = [[t for t in texts[self.spent :] if t not in read] for texts in classes]
        return self.window(classes, n, offset, split)


class ImdbContainsBad(Task, key=TaskKind.IMDB_CONTAINS_BAD):
    """Planted fake: label 1 iff the review has the whole word "bad", any case. The input words carry the answer, so the
    expectation under test is that no layer adds beyond its embeddings (UNVERIFIED: context could still help decode it)."""

    def texts(self, n: int, seed: int, split: Split, offset: int) -> tuple[list[str], np.ndarray]:
        split = self.train_only(split)
        rows = [t for t, _ in self.reviews(split, seed)]
        has = [re.search(r"\bbad\b", t, re.IGNORECASE) is not None for t in rows]
        return self.window([[t for t, h in zip(rows, has, strict=True) if h is c] for c in (True, False)], n, offset, split)


class ImdbRandomLabels(Task, key=TaskKind.IMDB_RANDOM_LABELS):
    """Planted fake: sentiment's texts, their balanced labels permuted by (seed, n, offset), so no model can know them."""

    def texts(self, n: int, seed: int, split: Split, offset: int) -> tuple[list[str], np.ndarray]:
        texts, labels = Task.of(TaskKind.IMDB_SENTIMENT).texts(n, seed, self.train_only(split), offset)
        return texts, np.random.default_rng([seed, n, offset]).permutation(labels)
