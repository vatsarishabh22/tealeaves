"""A claim measured row by row (stored as it goes), then judged: test A's nulls by `check`, label shuffles by `sanity`."""

from __future__ import annotations

from enum import StrEnum
from functools import cache
from importlib.metadata import version
from pathlib import Path

import numpy as np
import torch
from pydantic import Field, JsonValue

from tealeaves.adapters.models import ModelAdapter
from tealeaves.adapters.nulls import NullKind, NullModel
from tealeaves.adapters.probes import LinearSettings, Probe, ProbeKind
from tealeaves.adapters.revisions import Revisions
from tealeaves.adapters.tasks import Split, Task, TaskKind
from tealeaves.core.contracts import FrozenModel, LayerVerdict, Preregistration, ProbeScores
from tealeaves.core.policy import VerdictPolicy
from tealeaves.core.sanity import ShuffleSanity, shuffle_sanity
from tealeaves.runner.store import RowStore


class Shared(StrEnum):
    """Eval texts that are also design texts (IMDb repeats some reviews): refuse the claim, or drop every copy."""

    REFUSE = "refuse"
    DROP = "drop"


class TextSelection(FrozenModel):
    n: int = Field(gt=0)
    seed: int = Field(ge=0)
    split: Split
    offset: int = Field(ge=0)


class Claim(FrozenModel):
    """Everything that changes a measured row. The verdict rules, B included, are the preregistration's."""

    adapter: ModelAdapter
    task: TaskKind
    design: TextSelection
    evaluation: TextSelection
    probe: LinearSettings
    null: NullKind
    shared: Shared = Shared.REFUSE


class CheckResult(FrozenModel):
    claim: Claim
    preregistration: Preregistration
    store: str  # the file the rows live in, named by the hash of their identity
    dropped: int  # eval texts dropped as also in the design set
    verdicts: tuple[LayerVerdict, ...]


class SanityResult(FrozenModel):
    claim: Claim
    preregistration: Preregistration
    store: str
    dropped: int
    sanity: ShuffleSanity


def check(claim: Claim, preregistration: Preregistration, root: Path) -> CheckResult:
    """The trained model, then nulls 0..B-1, each probe fit on the design texts and graded on the eval texts (paired);
    rows already in the store are not measured again, so a killed run resumes and a new margin measures nothing."""
    if not NullModel.of(claim.null).judged:
        raise ValueError(f"null {claim.null} is not one of test A's nulls: it is read as a sanity check or a curve")
    store, dropped = _measure(claim, preregistration.n_null, root)
    scores = ProbeScores.from_arrays(store.null(preregistration.n_null), store.correct())
    return CheckResult(claim=claim, preregistration=preregistration, store=store.path.name, dropped=dropped,
                       verdicts=VerdictPolicy(preregistration).decide(scores))


def sanity(claim: Claim, preregistration: Preregistration, root: Path) -> SanityResult:
    """The probe on the trained model's features with the design labels permuted, shuffles 0..n_shuffle-1."""
    if not NullModel.of(claim.null).sanity:
        raise ValueError(f"the sanity check reads label shuffles, got null {claim.null}")
    store, dropped = _measure(claim, preregistration.n_shuffle, root)
    found = shuffle_sanity(store.rows()["trained"], store.null(preregistration.n_shuffle), preregistration.shuffle_tolerance,
                           chance=1 / Task.of(claim.task).classes())
    return SanityResult(claim=claim, preregistration=preregistration, store=store.path.name, dropped=dropped, sanity=found)


def identity(claim: Claim) -> dict[str, JsonValue]:
    """Everything a stored row depends on, and nothing else: another pin elsewhere must not rename the store."""
    libraries = ("torch", "transformers", "tokenizers", "scikit-learn", "scipy", "numpy")  # scipy: the probe's solver
    return {"claim": claim.model_dump(mode="json"), "pins": {"model": Revisions.model(claim.adapter.name)},
            "measured_on": {"device": claim.adapter.device(), **{m: version(m) for m in libraries}},
            **Task.of(claim.task).identity()}


def _measure(claim: Claim, n: int, root: Path) -> tuple[RowStore, int]:
    """Rows `trained`, 0..n-1 of the claim's store, measuring only those missing. A null that keeps the trained model
    reuses its features, taken once and only if a row is missing."""
    null, a = NullModel.of(claim.null), claim.adapter
    task = Task.of(claim.task)
    (dx, dy), (ex, ey) = (task.texts(s.n, s.seed, s.split, s.offset) for s in (claim.design, claim.evaluation))
    shared = set(dx) & set(ex)
    if shared and claim.shared != Shared.DROP:  # by value (model_copy can leave a str): graded on texts it learned from
        raise ValueError(f"{len(shared)} texts are in both the design and the eval set")
    kept = [t not in shared for t in ex]
    ex, ey = [t for t, k in zip(ex, kept, strict=True) if k], ey[np.array(kept)]
    if not ex:
        raise ValueError(f"every one of the {len(kept)} eval texts is also a design text: nothing left to grade")
    store = RowStore(root, a.name.split("/")[-1], identity(claim))
    design, graded = a.tokenize(dx), a.tokenize(ex)
    trained = a.trained()

    @cache
    def trained_features() -> tuple[np.ndarray, np.ndarray]:
        return a.features(trained, design), a.features(trained, graded)

    def correct(model: torch.nn.Module | None, labels: np.ndarray) -> np.ndarray:
        fd, fe = trained_features() if model is None else (a.features(model, design), a.features(model, graded))
        return Probe.of(ProbeKind.LINEAR).correct(fd, labels, fe, ey, claim.probe)

    if "trained" not in store.rows():
        found = correct(None, dy)
        store.keep(found)
        store.add("trained", found.mean(1))
    store.fill((str(i) for i in range(n)), lambda i: correct(null.model(a.name, int(i)), null.labels(dy, int(i))).mean(1))
    return store, kept.count(False)
