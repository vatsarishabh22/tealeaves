"""Adapter rules that need no download, so CI runs them (skipped without torch)."""

from __future__ import annotations

import pytest

pytest.importorskip("torch")

import numpy as np
import torch
from pydantic import ValidationError

from tealeaves.adapters.models import ModelAdapter
from tealeaves.adapters.nulls import CheckpointStep, NullKind, NullModel
from tealeaves.adapters.probes import LinearSettings, Probe, ProbeKind
from tealeaves.adapters.revisions import Revisions
from tealeaves.adapters.tasks import Split, Task, TaskKind


@pytest.fixture
def linear_init(monkeypatch: pytest.MonkeyPatch) -> None:
    """A null's init without a download: a 2x2 Linear stands in for the model."""
    monkeypatch.setattr("tealeaves.adapters.nulls.AutoConfig.from_pretrained", lambda *a, **k: None)
    monkeypatch.setattr("tealeaves.adapters.nulls.AutoModel.from_config", lambda _: torch.nn.Linear(2, 2))


@pytest.mark.parametrize(("cuda", "mps", "expected"), [(True, True, "cuda"), (False, True, "mps"), (False, False, "cpu")])
def test_device_prefers_cuda_then_mps_then_cpu(monkeypatch: pytest.MonkeyPatch, cuda: bool, mps: bool, expected: str) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: cuda)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: mps)
    ModelAdapter.device.cache_clear()
    try:
        assert ModelAdapter.device() == expected
    finally:
        ModelAdapter.device.cache_clear()


def test_unpinned_model_or_dataset_is_refused() -> None:
    assert len(Revisions.model("gpt2")) == 40
    with pytest.raises(KeyError, match="no pinned revision"):
        Revisions.model("some/unpinned-model")
    with pytest.raises(KeyError, match="no pinned revision"):
        Revisions.dataset("some/dataset")


def test_a_pin_must_be_a_full_commit() -> None:
    with pytest.raises(ValidationError, match="pattern"):
        CheckpointStep(step="0", repo="EleutherAI/pythia-160m", revision="step0")  # a branch can move
    with pytest.raises(ValidationError, match="pattern"):
        Revisions(models={"gpt2": "main"}, datasets={})


@pytest.mark.parametrize("index", [-1, 7])
def test_checkpoint_index_out_of_range_is_refused(index: int) -> None:
    with pytest.raises(IndexError, match="has 7 checkpoint nulls"):
        NullModel.of(NullKind.CHECKPOINT).model("bert-base-uncased", index)


def test_seeding_a_null_leaves_the_callers_random_state_alone(linear_init: None) -> None:
    torch.manual_seed(123)
    expected = torch.rand(3)
    torch.manual_seed(123)
    a = NullModel.fresh("gpt2", 7)
    assert torch.equal(torch.rand(3), expected)  # the caller's stream is untouched
    b = NullModel.fresh("gpt2", 7)
    assert isinstance(a, torch.nn.Linear) and isinstance(b, torch.nn.Linear)
    assert torch.equal(a.weight, b.weight)  # and the null is still reproducible


def test_loading_weights_leaves_the_callers_random_state_alone(monkeypatch: pytest.MonkeyPatch) -> None:
    def from_pretrained(*a: object, **k: object) -> torch.nn.Module:  # like roberta-base's pooler, drawn at random
        return torch.nn.Linear(2, 2)

    monkeypatch.setattr("tealeaves.adapters.models.AutoModel.from_pretrained", from_pretrained)
    torch.manual_seed(123)
    expected = torch.rand(3)
    torch.manual_seed(123)
    with torch.device("meta"):  # a GPU default would load onto the GPU and draw the missing weights from its stream
        loaded = ModelAdapter.load("roberta-base", "0" * 40)
    assert isinstance(loaded, torch.nn.Linear) and loaded.weight.device.type == "cpu" and not loaded.training
    assert torch.equal(torch.rand(3), expected)


def test_loader_refuses_a_revision_that_can_move() -> None:
    with pytest.raises(ValidationError, match="pattern"):
        ModelAdapter.load("gpt2", "main")


def test_a_negative_null_index_is_refused_by_every_kind(linear_init: None) -> None:
    with pytest.raises(IndexError, match="must be >= 0, got -1"):
        NullModel.of(NullKind.FULL).model("gpt2", -1)
    with pytest.raises(IndexError, match="must be >= 0, got -1"):
        NullModel.of(NullKind.LABEL_SHUFFLE).labels(np.array([0, 1]), -1)


def test_a_null_is_built_on_the_cpu_whatever_the_default_device(linear_init: None) -> None:
    with torch.device("meta"):  # a GPU default would draw from its own, unseeded generator
        null = NullModel.fresh("gpt2", 7)
    assert isinstance(null, torch.nn.Linear) and null.weight.device.type == "cpu"


def test_test_split_is_served_at_seed_0_only() -> None:
    with pytest.raises(ValueError, match="seed 0 only, got seed 1"):
        Task.of(TaskKind.IMDB_SENTIMENT).texts(64, 1, Split.TEST, 0)


@pytest.mark.parametrize("split", ["test[:100%]", "train+test"])
def test_a_sliced_or_joined_split_is_refused(split: str) -> None:
    with pytest.raises(ValueError, match="is not a valid Split"):
        Task.of(TaskKind.IMDB_SENTIMENT).texts(64, 1, split, 0)  # pyright: ignore[reportArgumentType]


def test_data_served_from_another_commit_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    class Newest:  # what datasets serves offline: the newest cached copy, whatever the pin
        cache_files = ({"filename": "/hf/stanfordnlp___imdb/plain_text/0.0.0/" + "f" * 40 + "/imdb-test.arrow"},)

    monkeypatch.setattr("tealeaves.adapters.tasks.load_dataset", lambda *a, **k: Newest())
    with pytest.raises(ValueError, match="not the pinned commit"):
        Task.of(TaskKind.IMDB_SENTIMENT).texts(64, 0, Split.TEST, 0)


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="needs Apple's GPU")
def test_seeding_a_null_leaves_the_gpu_random_state_alone(linear_init: None) -> None:
    torch.mps.manual_seed(123)
    expected = torch.rand(3, device="mps").cpu()
    torch.mps.manual_seed(123)
    NullModel.fresh("gpt2", 7)
    assert torch.equal(torch.rand(3, device="mps").cpu(), expected)


def test_a_null_must_replace_exactly_one_thing() -> None:
    with pytest.raises(TypeError, match="replaces \\[\\]"):
        class Nothing(NullModel, key="nothing"):
            pass
    with pytest.raises(TypeError, match="replaces \\['model', 'labels'\\]"):
        class Both(NullModel, key="both"):
            def model(self, name: str, index: int) -> torch.nn.Module:
                return torch.nn.Linear(1, 1)

            def labels(self, labels: np.ndarray, index: int) -> np.ndarray:
                return labels


def test_null_models_come_back_in_eval_mode(linear_init: None) -> None:  # a new module starts in train
    assert not NullModel.fresh("gpt2", 0).training


def test_probe_refuses_labels_that_do_not_match_the_texts() -> None:
    x = np.random.default_rng(0).normal(size=(2, 20, 3))
    y = np.array([0, 1] * 10)
    with pytest.raises(ValueError, match="eval_y has shape \\(1,\\)"):
        Probe.of(ProbeKind.LINEAR).correct(x, y, x, np.array([1]), LinearSettings(C=1.0, scaler=True))
