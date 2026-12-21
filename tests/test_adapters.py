"""Adapter rules that need no download, so CI runs them (skipped without torch)."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

pytest.importorskip("torch")

import numpy as np
import torch
from pydantic import ValidationError
from transformers import BatchEncoding

from tealeaves.adapters.models import Forward, ModelAdapter
from tealeaves.adapters.nulls import CheckpointStep, NullKind, NullModel
from tealeaves.adapters.probes import LinearSettings, Probe, ProbeKind
from tealeaves.adapters.revisions import Revisions
from tealeaves.adapters.tasks import ImdbSentiment, Split, Task, TaskKind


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


@pytest.mark.parametrize("root", ["/hf/stanfordnlp___imdb/plain_text/0.0.0/", "C:\\hf\\stanfordnlp___imdb\\plain_text\\0.0.0\\"])
def test_the_pinned_commit_is_found_on_either_path_style_and_a_longer_folder_name_is_not_it(
        root: str, monkeypatch: pytest.MonkeyPatch) -> None:
    pin = Revisions.dataset("stanfordnlp/imdb")

    class Served:  # a Windows cache path has backslashes: a "/<pin>/" substring test refused the right commit there
        def __init__(self, folder: str) -> None:
            self.cache_files = ({"filename": f"{root}{folder}{root[-1]}imdb-train.arrow"},)

        def shuffle(self, seed: int) -> Served:
            return self

        def __getitem__(self, column: str) -> list[object]:
            return {"text": ["a review"], "label": [1]}[column]

    for folder, ok in ((pin, True), (pin + "0", False)):
        monkeypatch.setattr("tealeaves.adapters.tasks.load_dataset", lambda *a, f=folder, **k: Served(f))
        if ok:
            assert Task.reviews(Split.TRAIN, 0) == [("a review", 1)]
        else:
            with pytest.raises(ValueError, match="not the pinned commit"):
                Task.reviews(Split.TRAIN, 0)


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


class _Stub(torch.nn.Module):
    """Two layers of small integers, so every sum is exact and every forward mode must give the same features.
    Records what each batch looked like: its texts (first token), its width, and whether fp16 autocast was on."""

    def __init__(self) -> None:
        super().__init__()
        self.emb = torch.nn.Embedding(64, 4)
        self.emb.weight.data = torch.randint(-8, 8, (64, 4), generator=torch.Generator().manual_seed(0)).float()
        self.seen: list[tuple[list[int], int, bool]] = []

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor, output_hidden_states: bool) -> SimpleNamespace:
        self.seen.append((input_ids[:, 0].tolist(), input_ids.shape[1], torch.is_autocast_enabled(input_ids.device.type)))
        h = self.emb(input_ids)
        return SimpleNamespace(hidden_states=(h, 2 * h + 1))


def _encoding(lengths: list[int], left: bool = False) -> BatchEncoding:
    """Text i starts with token 10 + i and is padded (pad 0) to the longest, on the right unless `left`."""
    width = max(lengths)
    ids = [[10 + i] + [1 + (i + j) % 9 for j in range(n - 1)] for i, n in enumerate(lengths)]
    pad = (lambda row, p: p + row) if left else (lambda row, p: row + p)
    return BatchEncoding({"input_ids": torch.tensor([pad(r, [0] * (width - len(r))) for r in ids]),
                          "attention_mask": torch.tensor([pad([1] * n, [0] * (width - n)) for n in lengths])})


def _runs_here(forward: Forward) -> bool:
    return not (forward.half and ModelAdapter.device() == "cpu")


def test_the_default_forward_is_padded_and_fp16_is_refused_where_it_would_run_on_the_cpu(
        monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(ModelAdapter, "device", staticmethod(lambda: "cpu"))  # cached: patched, so a GPU host checks it too
    assert ModelAdapter(name="gpt2", max_len=8).forward is Forward.PADDED  # the only mode equal to Phase 0
    saved = ModelAdapter.model_validate_json('{"name": "gpt2", "max_len": 8, "forward": "bucketed_fp16"}')  # a GPU run's config
    for adapter in (saved, ModelAdapter(name="gpt2", max_len=8).model_copy(update={"forward": Forward.BUCKETED_FP16})):
        with pytest.raises(ValueError, match="needs a GPU; on the CPU use bucketed"):
            adapter.features(_Stub(), _encoding([2, 1]))


def test_every_forward_mode_gives_the_texts_features_in_their_order() -> None:
    enc = _encoding([5, 2, 5, 5, 1])
    padded, *fast = (ModelAdapter(name="gpt2", max_len=8, batch=2, forward=f).features(_Stub(), enc)
                     for f in Forward if _runs_here(f))
    assert padded.shape == (2, 5, 4) and fast and all(np.array_equal(f, padded) for f in fast)


def test_bucketed_modes_refuse_a_mask_that_is_not_right_padded_where_padded_pools_it_right() -> None:
    """A cut keeps each row's first columns: a left pad or a gap would keep pads and drop real tokens."""
    right, left = _encoding([5, 2, 5]), _encoding([5, 2, 5], left=True)
    gap = BatchEncoding({**right, "attention_mask": torch.tensor([[1, 1, 0, 1, 1], [1, 1, 0, 0, 0], [1] * 5])})
    padded = ModelAdapter(name="gpt2", max_len=8)
    assert np.array_equal(padded.features(_Stub(), left), padded.features(_Stub(), right))
    for forward in filter(_runs_here, (Forward.BUCKETED, Forward.BUCKETED_FP16)):
        for enc in (left, gap):
            with pytest.raises(ValueError, match="needs right-padded encodings"):
                ModelAdapter(name="gpt2", max_len=8, forward=forward).features(_Stub(), enc)


@pytest.mark.skipif(ModelAdapter.device() == "cpu", reason="an encoding already on a GPU needs a GPU")
def test_every_mode_takes_an_encoding_already_on_the_gpu() -> None:
    enc = _encoding([5, 2, 5, 5, 1])
    on_gpu = BatchEncoding({k: v.to(ModelAdapter.device()) for k, v in enc.items()})
    for forward in Forward:
        adapter = ModelAdapter(name="gpt2", max_len=8, batch=2, forward=forward)
        assert np.array_equal(adapter.features(_Stub(), on_gpu), adapter.features(_Stub(), enc)), forward


@pytest.mark.parametrize(("forward", "batches"), [
    (Forward.PADDED, [([10, 11], 5, False), ([12, 13], 5, False), ([14], 5, False)]),
    # longest first, ties (texts 0, 2, 3 at 5 tokens) in their own order, each batch cut to its longest text
    (Forward.BUCKETED, [([10, 12], 5, False), ([13, 11], 5, False), ([14], 1, False)]),
    (Forward.BUCKETED_FP16, [([10, 12], 5, True), ([13, 11], 5, True), ([14], 1, True)]),
])
def test_each_mode_builds_its_batches(forward: Forward, batches: list[tuple[list[int], int, bool]]) -> None:
    if not _runs_here(forward):
        pytest.skip("fp16 runs on a GPU only; its refusal on the CPU is tested above")
    adapter = ModelAdapter(name="gpt2", max_len=8, batch=2, forward=forward)
    stub = _Stub()
    adapter.features(stub, _encoding([5, 2, 5, 5, 1]))
    assert stub.seen == batches


def test_tied_texts_keep_their_order_so_a_call_always_builds_the_same_batches(monkeypatch: pytest.MonkeyPatch) -> None:
    """torch's default sort reorders ties from about 40 texts on (measured on the CPU); at max_len many texts tie."""
    monkeypatch.setattr(ModelAdapter, "device", staticmethod(lambda: "cpu"))
    lengths = [1 + (7 * i) % 3 for i in range(48)]
    stub = _Stub()
    ModelAdapter(name="gpt2", max_len=8, batch=4, forward=Forward.BUCKETED).features(stub, _encoding(lengths))
    seen = [first - 10 for rows, _, _ in stub.seen for first in rows]
    assert seen == sorted(range(48), key=lambda i: -lengths[i])  # Python's sort is stable


@pytest.mark.parametrize("kind", [TaskKind.IMDB_CONTAINS_BAD, TaskKind.IMDB_RANDOM_LABELS])
def test_a_planted_fake_reads_the_train_split_only(kind: TaskKind) -> None:
    with pytest.raises(ValueError, match="train split only, got test"):
        Task.of(kind).texts(64, 0, Split.TEST, 0)


def test_contains_bad_labels_the_whole_word_in_any_case(monkeypatch: pytest.MonkeyPatch) -> None:
    rows = ["Bad.", "so BAD", "badly done", "a badge", "not-bad", "fine", "good", "bad!"]
    monkeypatch.setattr(Task, "reviews", staticmethod(lambda split, seed: [(t, 0) for t in rows]))
    texts, labels = Task.of(TaskKind.IMDB_CONTAINS_BAD).texts(6, 0, Split.TRAIN, 0)
    assert texts == ["Bad.", "so BAD", "not-bad", "badly done", "a badge", "fine"] and labels.tolist() == [1, 1, 1, 0, 0, 0]


def test_random_labels_are_a_seeded_balanced_permutation_of_sentiments(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(ImdbSentiment, "texts", lambda self, n, seed, split, offset: (
        [f"t{offset + i}" for i in range(n)], np.array([1] * (n // 2) + [0] * (n // 2))))
    task = Task.of(TaskKind.IMDB_RANDOM_LABELS)
    texts, labels = task.texts(40, 0, Split.TRAIN, 0)
    assert texts == [f"t{i}" for i in range(40)] and labels.sum() == 20
    assert np.array_equal(labels, task.texts(40, 0, Split.TRAIN, 0)[1])  # the same claim, the same labels
    assert not np.array_equal(labels, np.array([1] * 20 + [0] * 20))
    assert not np.array_equal(labels, task.texts(40, 1, Split.TRAIN, 0)[1])
    assert not np.array_equal(labels, task.texts(40, 0, Split.TRAIN, 40)[1])  # design and eval draw apart
