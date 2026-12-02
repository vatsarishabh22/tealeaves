"""Every model and dataset is loaded at a pinned commit, so a Hugging Face re-upload cannot change a verdict."""

from __future__ import annotations

import json
from functools import cache
from importlib.resources import files
from typing import Annotated

from pydantic import Field

from tealeaves.core.contracts import FrozenModel

Commit = Annotated[str, Field(pattern=r"^[0-9a-f]{40}$")]  # a full commit hash: a branch or tag can move


class Revisions(FrozenModel):
    """Packaged `revisions.json`; a model or dataset without a row is refused, never loaded at `main`.
    Training checkpoints are pinned per step in `checkpoints.json`."""

    models: dict[str, Commit]
    datasets: dict[str, Commit]

    @staticmethod
    @cache
    def pinned() -> Revisions:
        return Revisions.model_validate(json.loads((files("tealeaves.adapters") / "revisions.json").read_text()))

    @classmethod
    def model(cls, name: str) -> str:
        return cls._find(cls.pinned().models, name, "model")

    @classmethod
    def dataset(cls, name: str) -> str:
        return cls._find(cls.pinned().datasets, name, "dataset")

    @staticmethod
    def _find(rows: dict[str, str], name: str, kind: str) -> str:
        if name not in rows:
            raise KeyError(f"{kind} {name!r} has no pinned revision; add its commit to revisions.json "
                           f"(pinned: {sorted(rows)})")
        return rows[name]
