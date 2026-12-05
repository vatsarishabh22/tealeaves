"""One claim's measured rows on disk: appended as measured, resumed after a crash, never mixed across identities.
No torch here: the store neither knows nor cares how a row was measured."""

from __future__ import annotations

import hashlib
import io
import json
import os
from collections.abc import Callable, Iterable, Mapping
from pathlib import Path

import numpy as np
from pydantic import JsonValue


class RowStore:
    """A JSONL file: line 1 is the identity, then one `{"row": name, "acc": [...]}` line per row, each fsynced.
    The trained model's per-text correctness is an .npy beside it, renamed into place before its row is written."""

    def __init__(self, root: Path, label: str, identity: Mapping[str, JsonValue]) -> None:
        head = json.dumps({"identity": identity}, sort_keys=True) + "\n"
        self.path = Path(root) / f"{label}_{hashlib.sha256(head.encode()).hexdigest()[:16]}.jsonl"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if not self.path.exists():
            self._replace(self.path, head.encode())
        text = self.path.read_bytes()
        if not text.startswith(head.encode()):
            raise ValueError(f"{self.path} holds another identity")
        if not text.endswith(b"\n"):  # a crash mid-append: cut the torn line, its row is measured again
            with self.path.open("r+b") as fh:
                fh.truncate(text.rindex(b"\n") + 1)

    def rows(self) -> dict[str, np.ndarray]:
        try:
            return {r["row"]: np.array(r["acc"]) for r in map(json.loads, self.path.read_text().splitlines()[1:])}
        except json.JSONDecodeError as e:  # only the last line can tear, and opening cut it
            raise ValueError(f"{self.path} has a broken line before its last: refusing to read a damaged store") from e

    def add(self, name: str, acc: np.ndarray) -> None:
        with self.path.open("a") as fh:
            fh.write(json.dumps({"row": name, "acc": np.asarray(acc).tolist()}) + "\n")
            fh.flush()
            os.fsync(fh.fileno())

    def fill(self, names: Iterable[str], measure: Callable[[str], np.ndarray]) -> None:
        """Measure and add every named row the store lacks, in order."""
        done = self.rows()
        for name in names:
            if name not in done:
                self.add(name, measure(name))

    def keep(self, correct: np.ndarray) -> None:
        """The trained model's per-text correctness, saved before its `trained` row, so the row proves the file whole."""
        buf = io.BytesIO()
        np.save(buf, np.asarray(correct, dtype=bool))
        self._replace(self.path.with_suffix(".npy"), buf.getvalue())

    def correct(self) -> np.ndarray:
        if "trained" not in self.rows():
            raise KeyError(f"{self.path} has no trained row yet")
        return np.load(self.path.with_suffix(".npy"))

    def null(self, n: int) -> np.ndarray:
        """Rows 0..n-1 exactly, (n, layers): a store holding more rows judged at B=n uses the first n."""
        rows = self.rows()
        missing = [i for i in range(n) if str(i) not in rows]
        if missing:
            raise ValueError(f"{self.path} lacks {len(missing)} of nulls 0..{n - 1}, first {missing[0]}")
        return np.array([rows[str(i)] for i in range(n)])

    @staticmethod
    def _replace(path: Path, data: bytes) -> None:
        tmp = path.with_name(path.name + ".tmp")
        with tmp.open("wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)  # whole or absent, never half written
