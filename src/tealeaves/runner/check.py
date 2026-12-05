"""A claim measured row by row (stored as it goes), then judged by the preregistration."""

from __future__ import annotations

from importlib.metadata import version
from pathlib import Path

import numpy as np
import torch
from pydantic import Field

from tealeaves.adapters.models import ModelAdapter
from tealeaves.adapters.nulls import NullKind, NullModel
from tealeaves.adapters.probes import LinearSettings, Probe, ProbeKind
from tealeaves.adapters.revisions import Revisions
from tealeaves.adapters.tasks import Split, Task, TaskKind
from tealeaves.core.contracts import FrozenModel, LayerVerdict, Preregistration, ProbeScores
from tealeaves.core.policy import VerdictPolicy
from tealeaves.runner.store import RowStore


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


class CheckResult(FrozenModel):
    claim: Claim
    preregistration: Preregistration
    store: str  # the file the rows live in, named by the hash of their identity
    verdicts: tuple[LayerVerdict, ...]


def check(claim: Claim, preregistration: Preregistration, root: Path) -> CheckResult:
    """The trained model, then nulls 0..B-1, each probe fit on the design texts and graded on the eval texts (paired);
    rows already in the store are not measured again, so a killed run resumes and a new margin measures nothing."""
    null, a = NullModel.of(claim.null), claim.adapter
    if not null.judged:
        raise ValueError(f"null {claim.null} is not one of test A's nulls: it is read as a sanity check or a curve (3b)")
    task = Task.of(claim.task)
    (dx, dy), (ex, ey) = (task.texts(s.n, s.seed, s.split, s.offset) for s in (claim.design, claim.evaluation))
    shared = set(dx) & set(ex)
    if shared:  # a probe graded on texts it learned from
        raise ValueError(f"{len(shared)} texts are in both the design and the eval set")
    identity = {"claim": claim.model_dump(mode="json"), "pins": Revisions.pinned().model_dump(mode="json"),
                "measured_on": {"device": a.device(), **{m: version(m) for m in ("torch", "transformers", "scikit-learn",
                                                                               "numpy")}}}
    store = RowStore(root, a.name.split("/")[-1], identity)
    design, graded = a.tokenize(dx), a.tokenize(ex)
    trained = a.trained()

    def correct(model: torch.nn.Module | None, labels: np.ndarray) -> np.ndarray:
        model = trained if model is None else model  # a null that keeps the trained model replaces the labels
        return Probe.of(ProbeKind.LINEAR).correct(a.features(model, design), labels, a.features(model, graded), ey,
                                                  claim.probe)

    if "trained" not in store.rows():
        found = correct(trained, dy)
        store.keep(found)
        store.add("trained", found.mean(1))
    store.fill((str(i) for i in range(preregistration.n_null)),
               lambda i: correct(null.model(a.name, int(i)), null.labels(dy, int(i))).mean(1))
    scores = ProbeScores.from_arrays(store.null(preregistration.n_null), store.correct())
    return CheckResult(claim=claim, preregistration=preregistration, store=store.path.name,
                       verdicts=VerdictPolicy(preregistration).decide(scores))
