"""`check` on a stub model and stub texts (no download, runs in CI): what it measures, what it reuses, what it refuses."""

from __future__ import annotations

import json
from importlib.metadata import version
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("torch")

import torch
from transformers import BatchEncoding

from tealeaves import Preregistration
from tealeaves.adapters.models import ModelAdapter
from tealeaves.adapters.nulls import BlocksReinit, NullKind
from tealeaves.adapters.probes import LinearProbe, LinearSettings
from tealeaves.adapters.revisions import Revisions
from tealeaves.adapters.tasks import ImdbSentiment, Split, TaskKind
from tealeaves.runner.check import Claim, Shared, TextSelection, check, sanity
from tealeaves.runner.store import RowStore


class _Stub(torch.nn.Module):
    def __init__(self, seed: int, tag: str) -> None:
        super().__init__()
        self.tag = tag
        self.emb = torch.nn.Embedding(64, 4)
        self.emb.weight.data = torch.randn(64, 4, generator=torch.Generator().manual_seed(seed))

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor, output_hidden_states: bool) -> SimpleNamespace:
        h = self.emb(input_ids)
        return SimpleNamespace(hidden_states=(h, torch.tanh(h) * 3))


def _claim(**change: object) -> Claim:
    split = TextSelection(n=16, seed=0, split=Split.TRAIN, offset=0)
    return Claim.model_validate({"adapter": ModelAdapter(name="gpt2", max_len=8), "task": TaskKind.IMDB_SENTIMENT,
                                 "design": split, "evaluation": split.model_copy(update={"offset": 8}),
                                 "probe": LinearSettings(C=1.0, scaler=True), "null": NullKind.BLOCKS} | change)


@pytest.fixture
def measured(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Stub texts, tokens and models; returns the log of every model the features were taken from."""
    log: list[str] = []
    monkeypatch.setattr(ModelAdapter, "device", staticmethod(lambda: "cpu"))
    monkeypatch.setattr(ImdbSentiment, "texts", lambda self, n, seed, split, offset: (
        [f"{c}{offset + i}" for c in "pn" for i in range(n // 2)], np.array([1] * (n // 2) + [0] * (n // 2))))
    monkeypatch.setattr(ModelAdapter, "tokenize", lambda self, texts: BatchEncoding({
        "input_ids": torch.tensor([[(int(t[1:]) + 32 * (t[0] == "n")) % 64, 1 + int(t[1:]) % 7] for t in texts]),
        "attention_mask": torch.ones(len(texts), 2, dtype=torch.long)}))
    monkeypatch.setattr(ModelAdapter, "trained", lambda self: _Stub(0, "trained"))
    monkeypatch.setattr(BlocksReinit, "model", lambda self, name, index: _Stub(index + 1, str(index)))
    features = ModelAdapter.features

    def spy(self: ModelAdapter, model: torch.nn.Module, enc: BatchEncoding) -> np.ndarray:
        assert isinstance(model, _Stub)
        log.append(model.tag)
        return features(self, model, enc)

    monkeypatch.setattr(ModelAdapter, "features", spy)
    return log


def _rules(rules: Preregistration, **change: object) -> Preregistration:
    return Preregistration.model_validate(rules.model_dump() | {"n_null": 3} | change)


def test_check_measures_trained_then_each_null_once_and_judges_them(measured: list[str], rules: Preregistration,
                                                                   tmp_path: Path) -> None:
    got = check(_claim(), _rules(rules), tmp_path)
    assert measured == ["trained", "trained", "0", "0", "1", "1", "2", "2"]  # design and eval features per model
    assert [v.layer for v in got.verdicts] == [0, 1] and {v.n_null for v in got.verdicts} == {3}


def test_a_new_margin_measures_nothing_and_a_larger_b_measures_only_the_new_nulls(
        measured: list[str], rules: Preregistration, tmp_path: Path) -> None:
    first = check(_claim(), _rules(rules), tmp_path)
    measured.clear()
    other = check(_claim(), _rules(rules, margin=0.3), tmp_path)
    assert measured == [] and other.store == first.store and other.preregistration.margin == 0.3
    grown = check(_claim(), _rules(rules, n_null=5), tmp_path)
    assert measured == ["3", "3", "4", "4"] and grown.verdicts[1].n_null == 5


def test_whatever_changes_a_row_is_another_store(measured: list[str], rules: Preregistration, tmp_path: Path) -> None:
    base = check(_claim(), _rules(rules), tmp_path).store
    for change in ({"probe": LinearSettings(C=0.5, scaler=True)}, {"adapter": ModelAdapter(name="gpt2", max_len=8, batch=4)}):
        assert check(_claim(**change), _rules(rules), tmp_path).store != base, change
    measured.clear()
    assert check(_claim(), _rules(rules), tmp_path).store == base and measured == []  # A, B, A: the first rows again


def test_check_refuses_overlapping_texts_and_nulls_test_a_does_not_judge(measured: list[str], rules: Preregistration,
                                                                         tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="8 texts are in both the design and the eval set"):
        check(_claim(evaluation=TextSelection(n=16, seed=0, split=Split.TRAIN, offset=4)), _rules(rules), tmp_path)
    for kind in (NullKind.LABEL_SHUFFLE, NullKind.CHECKPOINT):
        with pytest.raises(ValueError, match="not one of test A's nulls"):
            check(_claim(null=kind), _rules(rules), tmp_path)
    assert measured == []


def test_a_pin_the_claim_never_reads_keeps_the_store_and_its_own_pin_or_solver_moves_it(
        measured: list[str], rules: Preregistration, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    base = check(_claim(), _rules(rules), tmp_path).store
    table = Revisions.pinned()
    for models, moved in (({**table.models, "some/new-model": "a" * 40}, False), ({**table.models, "gpt2": "b" * 40}, True)):
        monkeypatch.setattr(Revisions, "pinned", staticmethod(lambda m=models: table.model_copy(update={"models": m})))
        assert (check(_claim(), _rules(rules), tmp_path).store != base) is moved, models
    datasets = {**table.datasets, "some/new-dataset": "c" * 40}
    monkeypatch.setattr(Revisions, "pinned", staticmethod(lambda: table.model_copy(update={"datasets": datasets})))
    assert check(_claim(), _rules(rules), tmp_path).store == base  # a dataset the claim never reads
    monkeypatch.setattr(Revisions, "pinned", staticmethod(lambda: table))
    monkeypatch.setattr("tealeaves.runner.check.version", lambda m: "0.0" if m == "scipy" else version(m))
    assert check(_claim(), _rules(rules), tmp_path).store != base  # an upgraded solver never resumes an old store


def test_identity_names_the_device_and_library_versions_and_correctness_lands_before_its_row(
        measured: list[str], rules: Preregistration, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    store = tmp_path / check(_claim(), _rules(rules), tmp_path).store
    measured_on = json.loads(store.read_text().splitlines()[0])["identity"]["measured_on"]
    assert measured_on["device"] == "cpu" and set(measured_on) == {"device", "torch", "transformers", "tokenizers",
                                                                 "scikit-learn", "scipy", "numpy"}
    monkeypatch.setattr(RowStore, "keep", lambda self, correct: pytest.fail("the crash came while saving correctness"))
    with pytest.raises(pytest.fail.Exception):
        check(_claim(probe=LinearSettings(C=2.0, scaler=True)), _rules(rules), tmp_path)
    fresh = next(p for p in tmp_path.glob("gpt2_*.jsonl") if p != store)
    assert len(fresh.read_text().splitlines()) == 1  # no trained row without its correctness


def test_label_shuffles_reuse_the_trained_features_and_a_full_store_takes_none(
        measured: list[str], rules: Preregistration, tmp_path: Path) -> None:
    claim, four = _claim(null=NullKind.LABEL_SHUFFLE), _rules(rules, n_shuffle=4)
    got = sanity(claim, four, tmp_path)
    assert measured == ["trained", "trained"]  # design and eval features, once for the trained row and 4 shuffles
    assert got.sanity.n_shuffle == 4 and got.store != check(_claim(), _rules(rules), tmp_path).store
    measured.clear()
    assert sanity(claim, four, tmp_path) == got and measured == []


def test_sanity_reads_chance_from_the_tasks_classes_and_a_task_identity_names_the_store(
        measured: list[str], rules: Preregistration, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    claim, four = _claim(null=NullKind.LABEL_SHUFFLE), _rules(rules, n_shuffle=4)
    plain = sanity(claim, four, tmp_path)
    chances: list[float] = []
    monkeypatch.setattr("tealeaves.runner.check.shuffle_sanity", lambda *a, chance: chances.append(chance) or plain.sanity)
    monkeypatch.setattr(ImdbSentiment, "classes", lambda self: 4)
    monkeypatch.setattr(ImdbSentiment, "identity", lambda self: {"data": {"file": "x"}})
    found = sanity(claim, four, tmp_path)
    head = json.loads((tmp_path / found.store).read_text().splitlines()[0])["identity"]
    assert chances == [0.25] and found.store != plain.store and head["data"] == {"file": "x"}


def test_sanity_reads_label_shuffles_only(measured: list[str], rules: Preregistration, tmp_path: Path) -> None:
    for kind in (NullKind.BLOCKS, NullKind.CHECKPOINT):
        with pytest.raises(ValueError, match="reads label shuffles, got null"):
            sanity(_claim(null=kind), _rules(rules), tmp_path)
    assert measured == []


def test_drop_removes_every_shared_eval_text_with_its_label(measured: list[str], rules: Preregistration, tmp_path: Path,
                                                            monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[tuple[list[str], np.ndarray]] = []
    tokenize, correct = ModelAdapter.tokenize, LinearProbe.correct
    monkeypatch.setattr(ModelAdapter, "tokenize", lambda self, texts: seen.append((texts, np.array([]))) or tokenize(self, texts))
    monkeypatch.setattr(LinearProbe, "correct", lambda self, dx, dy, ex, ey, s: seen.append(([], ey)) or correct(self, dx, dy, ex, ey, s))
    claim = _claim(evaluation=TextSelection(n=16, seed=0, split=Split.TRAIN, offset=6), shared=Shared.DROP)
    for refuse in (Shared.REFUSE, "refuse"):  # model_copy does not validate: a plain str must refuse too
        with pytest.raises(ValueError, match="4 texts are in both"):
            check(claim.model_copy(update={"shared": refuse}), _rules(rules), tmp_path)
    with pytest.raises(ValueError, match="nothing left to grade"):
        check(claim.model_copy(update={"evaluation": claim.design}), _rules(rules), tmp_path)
    got = check(claim, _rules(rules), tmp_path)
    graded, eval_y = seen[1][0], seen[2][1]  # tokenize design, tokenize eval, then the trained probe
    assert got.dropped == 4 and graded == [f"{c}{i}" for c in "pn" for i in range(8, 14)]
    assert eval_y.tolist() == [int(t[0] == "p") for t in graded]
    assert len(np.load((tmp_path / got.store).with_suffix(".npy"))[0]) == 12
