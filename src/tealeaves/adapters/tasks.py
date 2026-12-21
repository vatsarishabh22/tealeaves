"""What a claim is about: texts and their labels, drawn the same way for the trained model and every null."""

from __future__ import annotations

import hashlib
import json
import os
import re
import urllib.request
from abc import ABC, abstractmethod
from collections import Counter
from collections.abc import Mapping
from enum import StrEnum
from functools import cache
from importlib.resources import files
from pathlib import Path, PureWindowsPath
from types import MappingProxyType
from typing import ClassVar

import numpy as np
from datasets import load_dataset
from pydantic import Field, JsonValue

from tealeaves.adapters.revisions import Commit, Revisions
from tealeaves.core.contracts import FrozenModel
from tealeaves.core.plugin import Plugin


class TaskKind(StrEnum):
    IMDB_SENTIMENT = "imdb_sentiment"
    IMDB_CONTAINS_BAD = "imdb_contains_bad"
    IMDB_RANDOM_LABELS = "imdb_random_labels"
    SENTENCE_LENGTH = "sentence_length"  # the SentEval probing tasks, named as their files
    TREE_DEPTH = "tree_depth"
    TOP_CONSTITUENTS = "top_constituents"
    BIGRAM_SHIFT = "bigram_shift"
    PAST_PRESENT = "past_present"
    SUBJ_NUMBER = "subj_number"
    OBJ_NUMBER = "obj_number"
    ODD_MAN_OUT = "odd_man_out"
    COORDINATION_INVERSION = "coordination_inversion"


class Split(StrEnum):
    """Whole splits only: a sliced name (`test[:50%]`) would reach the test reviews past the holdout rule."""

    TRAIN = "train"
    TEST = "test"


class Task(Plugin, ABC):
    @abstractmethod
    def texts(self, n: int, seed: int, split: Split, offset: int) -> tuple[list[str], np.ndarray]:
        """n balanced texts and their labels 0..classes-1."""

    @abstractmethod
    def classes(self) -> int:
        """How many labels: the label-shuffle check's chance is 1/classes, never an assumed 0.5."""

    @abstractmethod
    def identity(self) -> dict[str, JsonValue]:
        """What a stored row depends on beyond the claim and the model's commit: the data it was drawn from."""

    @staticmethod
    def reviews(split: Split, seed: int) -> list[tuple[str, int]]:
        """IMDb's (text, sentiment) rows in one shuffle, from the pinned commit only."""
        pin = Revisions.dataset("stanfordnlp/imdb")
        ds = load_dataset("stanfordnlp/imdb", split=split, revision=pin)
        served = {f["filename"] for f in ds.cache_files}
        if not served or any(pin not in PureWindowsPath(f).parts for f in served):  # offline: the newest cached copy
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


class ImdbReviews:
    """An IMDb task's rows depend on the commit its reviews come from and on how many test reviews were spent."""

    spent: ClassVar[int] = 0

    def identity(self) -> dict[str, JsonValue]:
        return {"data": {"imdb": Revisions.dataset("stanfordnlp/imdb"), "spent": self.spent}}


class ImdbSentiment(ImdbReviews, Task, key=TaskKind.IMDB_SENTIMENT):
    """Per class, positions [offset, offset + n/2) of one shuffle; IMDb repeats some texts, so still de-duplicate.
    Phase 0 read the first `spent` test reviews per class at seed 0: the test split is served at seed 0 only, counted
    from the first review whose text was never read (84 later copies dropped)."""

    spent: ClassVar[int] = 8000

    def classes(self) -> int:
        return 2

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


class ImdbContainsBad(ImdbReviews, Task, key=TaskKind.IMDB_CONTAINS_BAD):
    """Planted fake: label 1 iff the review has the whole word "bad", any case. The input words carry the answer, so the
    expectation under test is that no layer adds beyond its embeddings (UNVERIFIED: context could still help decode it)."""

    def classes(self) -> int:
        return 2

    def texts(self, n: int, seed: int, split: Split, offset: int) -> tuple[list[str], np.ndarray]:
        split = self.train_only(split)
        rows = [t for t, _ in self.reviews(split, seed)]
        has = [re.search(r"\bbad\b", t, re.IGNORECASE) is not None for t in rows]
        return self.window([[t for t, h in zip(rows, has, strict=True) if h is c] for c in (True, False)], n, offset, split)


class ImdbRandomLabels(ImdbReviews, Task, key=TaskKind.IMDB_RANDOM_LABELS):
    """Planted fake: sentiment's texts, their balanced labels permuted by (seed, n, offset), so no model can know them."""

    def classes(self) -> int:
        return 2

    def texts(self, n: int, seed: int, split: Split, offset: int) -> tuple[list[str], np.ndarray]:
        texts, labels = Task.of(TaskKind.IMDB_SENTIMENT).texts(n, seed, self.train_only(split), offset)
        return texts, np.random.default_rng([seed, n, offset]).permutation(labels)


class SentEvalFile(FrozenModel):
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    classes: int = Field(ge=2)
    rows: dict[str, int]  # per split as released: two files are not round (sentence_length 99,996 train rows)


class SentEvalData(FrozenModel):
    """Packaged `senteval.json`: the probing files at one commit, each checked by hash before a row is read. The files
    are downloaded to a cache outside the repo and never redistributed (their licence is not stated)."""

    commit: Commit
    files: dict[str, SentEvalFile]

    @staticmethod
    @cache
    def pinned() -> SentEvalData:
        return SentEvalData.model_validate(json.loads((files("tealeaves.adapters") / "senteval.json").read_text()))

    def path(self, stem: str) -> Path:
        """The file, verified; downloaded once if the cache lacks it, refused if it can be neither found nor fetched."""
        want = self.files[stem].sha256
        cached = Path(os.environ.get("TEALEAVES_CACHE", Path.home() / ".cache" / "tealeaves")) / "senteval" / self.commit
        path = cached / f"{stem}.txt"
        if not path.exists():
            url = f"https://raw.githubusercontent.com/facebookresearch/SentEval/{self.commit}/data/probing/{stem}.txt"
            try:
                with urllib.request.urlopen(url, timeout=60) as reply:
                    body = reply.read()
            except OSError as e:
                raise RuntimeError(f"SentEval {stem} is not cached at {path} and could not be downloaded: {e}") from e
            if hashlib.sha256(body).hexdigest() != want:
                raise ValueError(f"SentEval {stem} downloaded from {url} does not match its pinned SHA-256")
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_name(path.name + ".tmp")
            tmp.write_bytes(body)
            os.replace(tmp, path)
        if hashlib.sha256(path.read_bytes()).hexdigest() != want:
            raise ValueError(f"{path} does not match its pinned SHA-256: delete it to download it again")
        return path

    @staticmethod
    @cache
    def rows(stem: str) -> tuple[tuple[str, ...], ...]:
        """(split, label, text) in file order, split on the first two tabs, no CSV quoting (a sentence may hold a tab or a quote mark)."""
        data = SentEvalData.pinned()
        rows = tuple(tuple(line.split("\t", 2)) for line in data.path(stem).read_text(encoding="utf-8").splitlines())
        found, pinned = Counter(r[0] for r in rows), data.files[stem]
        if any(len(r) != 3 for r in rows) or dict(found) != pinned.rows:
            raise ValueError(f"SentEval {stem} parsed to {dict(found)} rows per split, pinned {pinned.rows}")
        return rows


class SentEvalProbing:
    """A SentEval probing task, named by its key: the preregistered draw (studies/phase2/README.md) is this split's rows
    in file order, permuted by the seed, grouped by label in sorted string order, positions [offset, offset + n/k)."""

    stem: ClassVar[str]
    splits: ClassVar[Mapping[Split, str]] = MappingProxyType({Split.TRAIN: "tr", Split.TEST: "te"})  # `va`: no result

    def __init_subclass__(cls, key: TaskKind | None = None, **kwargs: object) -> None:
        cls.stem = str(key)
        super().__init_subclass__(key=key, **kwargs)  # type: ignore[call-arg]

    def classes(self) -> int:
        return SentEvalData.pinned().files[self.stem].classes

    def identity(self) -> dict[str, JsonValue]:
        data = SentEvalData.pinned()
        return {"data": {"senteval": data.commit, "file": self.stem, "sha256": data.files[self.stem].sha256,
                         "classes": self.classes()}}

    def texts(self, n: int, seed: int, split: Split, offset: int) -> tuple[list[str], np.ndarray]:
        k, tag = self.classes(), self.splits[Split(split)]
        if n <= 0 or n % k:
            raise ValueError(f"n must be a positive multiple of the {k} classes of {self.stem}, got {n}")
        rows = [(label, text) for s, label, text in SentEvalData.rows(self.stem) if s == tag]
        labels = sorted({label for label, _ in rows})
        if len(labels) != k:
            raise ValueError(f"{self.stem} {tag} has {len(labels)} labels, pinned {k}")
        groups: dict[str, list[str]] = {label: [] for label in labels}
        for i in np.random.default_rng(seed).permutation(len(rows)):
            groups[rows[i][0]].append(rows[i][1])
        per = n // k
        for label in labels:
            if offset < 0 or offset + per > len(groups[label]):
                raise ValueError(f"label {label!r} of {self.stem} {tag} has {len(groups[label])} texts; "
                                 f"offset {offset} + {per} does not fit")
        return [t for label in labels for t in groups[label][offset : offset + per]], np.repeat(np.arange(k), per)


class SentenceLength(SentEvalProbing, Task, key=TaskKind.SENTENCE_LENGTH): ...


class TreeDepth(SentEvalProbing, Task, key=TaskKind.TREE_DEPTH): ...


class TopConstituents(SentEvalProbing, Task, key=TaskKind.TOP_CONSTITUENTS): ...


class BigramShift(SentEvalProbing, Task, key=TaskKind.BIGRAM_SHIFT): ...


class PastPresent(SentEvalProbing, Task, key=TaskKind.PAST_PRESENT): ...


class SubjNumber(SentEvalProbing, Task, key=TaskKind.SUBJ_NUMBER): ...


class ObjNumber(SentEvalProbing, Task, key=TaskKind.OBJ_NUMBER): ...


class OddManOut(SentEvalProbing, Task, key=TaskKind.ODD_MAN_OUT): ...


class CoordinationInversion(SentEvalProbing, Task, key=TaskKind.COORDINATION_INVERSION): ...
