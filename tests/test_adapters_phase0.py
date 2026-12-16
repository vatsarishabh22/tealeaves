"""The adapters equal the frozen Phase 0 study exactly, on 64 texts of the cached models.
Needs the models and data: `pytest -m models` (skipped without torch)."""

from __future__ import annotations

import hashlib
import json
import re

import numpy as np
import pytest

pytest.importorskip("torch")
pytestmark = pytest.mark.models

import run as old
import torch

from tealeaves.adapters.models import Forward, ModelAdapter
from tealeaves.adapters.nulls import EarlyCheckpoint, NullKind, NullModel
from tealeaves.adapters.probes import LinearSettings, Probe, ProbeKind
from tealeaves.adapters.tasks import Split, Task, TaskKind


@pytest.fixture(scope="module")
def texts() -> tuple[list[str], np.ndarray]:
    new = Task.of(TaskKind.IMDB_SENTIMENT).texts(64, 0, Split.TRAIN, 0)
    ref = old.load_texts(64, 0, "review", Split.TRAIN, 0)
    assert new[0] == ref[0] and np.array_equal(new[1], ref[1])
    return new


def _same_weights(a: torch.nn.Module, b: torch.nn.Module) -> bool:
    """Every weight equal, except the pooler: roberta-base ships none, so it is random on every load, and the
    features read hidden states only, never the pooler."""
    sa, sb = a.state_dict(), b.state_dict()
    return sa.keys() == sb.keys() and all(torch.equal(sa[k].cpu(), sb[k].cpu()) for k in sa if not k.startswith("pooler."))


@pytest.mark.parametrize("name", ["bert-base-uncased", "roberta-base", "gpt2", "EleutherAI/pythia-160m"])
def test_features_nulls_and_probe_equal_phase0(name: str, texts: tuple[list[str], np.ndarray],
                                               monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(old, "DEVICE", ModelAdapter.device())  # both sides on one device (cuda hosts included)
    adapter = ModelAdapter(name=name, max_len=128)
    assert _same_weights(adapter.trained(), old.build_model("pretrained", "blocks", name))
    enc, ref_enc = adapter.tokenize(texts[0]), old.tokenize(texts[0], 128, name)
    assert all(torch.equal(enc[k], ref_enc[k]) for k in ref_enc)
    for kind, label in ((NullKind.BLOCKS, "blocks"), (NullKind.FULL, "full")):
        null = NullModel.of(kind).model(name, 3)
        assert null is not None and _same_weights(null, old.build_model("random_003", label, name)), kind
    blocks = NullModel.of(NullKind.BLOCKS).model(name, 3)
    assert blocks is not None
    feats = adapter.features(blocks, enc)
    assert np.array_equal(feats, old.layer_features(old.build_model("random_003", "blocks", name), ref_enc))
    y = NullModel.of(NullKind.LABEL_SHUFFLE).labels(texts[1], 7)
    assert np.array_equal(y, np.random.default_rng(7).permutation(texts[1]))
    assert NullModel.of(NullKind.LABEL_SHUFFLE).model(name, 7) is None
    got = Probe.of(ProbeKind.LINEAR).correct(feats[:, ::2], y[::2], feats[:, 1::2], texts[1][1::2],
                                               LinearSettings(C=0.01, scaler=True))
    assert np.array_equal(got, old.fit_grade(feats[:, ::2], y[::2], feats[:, 1::2], texts[1][1::2], True, 0.01))


@pytest.mark.parametrize("name", ["bert-base-uncased", "roberta-base", "gpt2", "EleutherAI/pythia-160m"])
def test_padded_equals_phase0_at_512_tokens_and_fast_modes_stay_close(name: str, texts: tuple[list[str], np.ndarray],
                                                                     monkeypatch: pytest.MonkeyPatch) -> None:
    """At 512 tokens texts differ in length, so a bucketed batch is really cut (at 128 nearly all fill the window)."""
    monkeypatch.setattr(old, "DEVICE", ModelAdapter.device())
    model = ModelAdapter(name=name, max_len=512).trained()
    enc = ModelAdapter(name=name, max_len=512).tokenize(texts[0])
    padded = ModelAdapter(name=name, max_len=512).features(model, enc)
    assert np.array_equal(padded, old.layer_features(model, old.tokenize(texts[0], 512, name)))
    scale = np.abs(padded).max(axis=(1, 2), keepdims=True)
    for forward, bound in ((Forward.BUCKETED, 1e-6), (Forward.BUCKETED_FP16, 2e-3)):  # MPS max 2.4e-7, 4.5e-4; CPU bucketed passes; CUDA unmeasured
        if forward.half and ModelAdapter.device() == "cpu":
            continue  # refused there
        fast = ModelAdapter(name=name, max_len=512, forward=forward).features(model, enc)
        assert (np.abs(fast - padded) / scale).max() <= bound, forward


@pytest.mark.skipif(ModelAdapter.device() == "cpu", reason="7000 texts x 3 modes per model: GPU only")
@pytest.mark.parametrize("name", ["bert-base-uncased", "roberta-base", "gpt2", "EleutherAI/pythia-160m"])
def test_fast_modes_flip_at_most_12_of_6000_texts_per_layer(name: str) -> None:
    """The owner's tolerance (0.002 per layer, 2026-12-03), at the sizes it was set for: 1000 design, 6000 eval texts."""
    task, settings = Task.of(TaskKind.IMDB_SENTIMENT), LinearSettings(C=0.01, scaler=True)
    (dx, dy), (ex, ey) = task.texts(1000, 0, Split.TRAIN, 0), task.texts(6000, 0, Split.TRAIN, 500)
    model = ModelAdapter(name=name, max_len=512).trained()
    encs = [ModelAdapter(name=name, max_len=512).tokenize(x) for x in (dx, ex)]  # the same in every mode
    correct = {}
    for forward in Forward:
        d, e = (ModelAdapter(name=name, max_len=512, forward=forward).features(model, enc) for enc in encs)
        correct[forward] = Probe.of(ProbeKind.LINEAR).correct(d, dy, e, ey, settings)
    for forward in (Forward.BUCKETED, Forward.BUCKETED_FP16):
        assert (correct[forward] != correct[Forward.PADDED]).sum(1).max() <= 12, forward


def test_checkpoint_rows_equal_phase0_at_pinned_commits() -> None:
    # the commit each step's branch pointed to when Phase 0 ran (read from its cache refs)
    phase0_commits = {
        "bert-base-uncased": [
            "93e2ee33230f548b15bebc8c936f0cb5ef17b37a",
            "8c40009a439f3e7f9c5844f1707a4a1c46197b99",
            "49397d8a5abe7a220e7adc5d9e10ded4c44f9c9b",
            "144b03be7bcb188b4c32b1b1d1b4588e3492de07",
            "6eb8d7b244d784fab45aa1905917622063585c8a",
            "7a3142802965daf1d830a8d7ef20fc07bb52a388",
            "6d16dba114c3c91aecee3526ffbaac84f7f5e90f",
            "acbb57400e56236672bd2d794196ff0280082a14",
        ],
        "EleutherAI/pythia-160m": [
            "0cf035e7d55e9b2fbec7f2db0c0c32670146b9b1",
            "700e8c2b860f97ff8fc55b237e75e92ada629553",
            "f711eaa4e5158955f6fcdff84a2145158b739f77",
            "b0f0e0245cd0942bcf9389f4145bc9c8cd2517fd",
            "13af86250de4e88e9c788ba8d7fb5b0e8a4afb7a",
            "aac0de458f9106a48f9e58f4ad7ba03f86753932",
        ],
    }
    null = EarlyCheckpoint.of(NullKind.CHECKPOINT)
    for name, (spec, steps) in old.CHECKPOINTS.items():
        row = null.row(name)
        assert [s.step for s in row.steps] == steps
        assert [s.repo for s in row.steps] == [spec(s)[0] for s in steps]
        assert [s.revision for s in row.steps] == phase0_commits[name]
    assert null.count("bert-base-uncased") == 7 and null.count("EleutherAI/pythia-160m") == 6  # trained 2000k not served
    early = null.model("bert-base-uncased", 1)
    assert early is not None and _same_weights(early, old.build_model("ckpt_20k", "blocks", "bert-base-uncased"))
    with pytest.raises(KeyError, match="publishes no checkpoints"):
        null.model("gpt2", 0)


def test_bad_inputs_are_refused_by_name() -> None:
    with pytest.raises(ValueError, match=r"texts \[1\] have no tokens"):
        ModelAdapter(name="gpt2", max_len=16).tokenize(["fine", ""])
    with pytest.raises(ValueError, match=r"texts \[1\] have no tokens"):  # BERT would pool its [CLS]/[SEP] alone
        ModelAdapter(name="bert-base-uncased", max_len=16).tokenize(["fine", "  "])
    task = Task.of(TaskKind.IMDB_SENTIMENT)
    with pytest.raises(ValueError, match="positive even"):
        task.texts(63, 0, Split.TRAIN, 0)
    with pytest.raises(ValueError, match="has 12500 reviews"):
        task.texts(64, 0, Split.TRAIN, 12490)
    with pytest.raises(ValueError, match="exceeds the 512 positions roberta-base has"):
        ModelAdapter(name="roberta-base", max_len=513).tokenize(["fine"])


def test_test_split_never_serves_a_review_phase0_read() -> None:
    task = Task.of(TaskKind.IMDB_SENTIMENT)
    read = set(old.load_texts(16000, 0, "review", Split.TEST, 0)[0])  # 0d/0e read below 5000, 0g 5000-7999, per class
    with pytest.raises(ValueError, match="class 1 of test has 4475 reviews"):  # 4500 unread positions, 25 copies
        task.texts(2 * 4476, 0, Split.TEST, 0)
    texts, _ = task.texts(2 * 4441, 0, Split.TEST, 0)  # every unread review of the smaller class (59 copies dropped)
    assert not read & set(texts)


def test_a_blocks_null_builds_whatever_the_default_device() -> None:
    with torch.device("meta"):  # stands in for a GPU default: the layer-0 check must stay where the models are
        null = NullModel.of(NullKind.BLOCKS).model("gpt2", 0)
    assert null is not None
    assert {p.device.type for p in null.parameters()} == {"cpu"}


def test_loading_roberta_leaves_the_callers_random_state_alone() -> None:
    torch.manual_seed(5)
    expected = torch.rand(3)
    torch.manual_seed(5)
    NullModel.of(NullKind.BLOCKS).model("roberta-base", 0)  # its checkpoint has no pooler: drawn at random on load
    assert torch.equal(torch.rand(3), expected)


def test_blocks_null_whose_embeddings_were_not_kept_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch.nn.Module, "load_state_dict", lambda self, *a, **k: None)  # the kept weights never land
    with pytest.raises(ValueError, match="layer 0 differs"):
        NullModel.of(NullKind.BLOCKS).model("gpt2", 0)


def test_contains_bad_on_imdb_train_is_the_measured_count_with_no_shared_text() -> None:
    rows = Task.reviews(Split.TRAIN, 0)
    assert (len(rows), sum(re.search(r"\bbad\b", t, re.IGNORECASE) is not None for t, _ in rows)) == (25000, 5904)
    task = Task.of(TaskKind.IMDB_CONTAINS_BAD)
    (dx, dy), (ex, ey) = task.texts(1000, 0, Split.TRAIN, 0), task.texts(6000, 0, Split.TRAIN, 1500)
    assert all((re.search(r"\bbad\b", t, re.IGNORECASE) is not None) == bool(y) for t, y in zip(dx + ex, [*dy, *ey]))
    assert not set(dx) & set(ex)


@pytest.mark.parametrize("kind, n, offset, sha256", [
    (TaskKind.IMDB_SENTIMENT, 1000, 0, "6e1e5e755011b8e0eaaf888666e18cbd90690054c9d833ea944a31b680984aab"),
    (TaskKind.IMDB_SENTIMENT, 6000, 1500, "cfe9c24840fbd8d3b46ec2af5b574f1da80cf41c9b6e1095e4680db522506825"),
    (TaskKind.IMDB_CONTAINS_BAD, 1000, 0, "22910b354952d7cad33b69d632e81d0a6549e52d1d12fcbb76d743c95c0f499c"),
    (TaskKind.IMDB_CONTAINS_BAD, 6000, 1500, "12c854b8e2a9d6b1f694e87d233c095468c80690a9ad954016f701551d8b24a5"),
    (TaskKind.IMDB_RANDOM_LABELS, 1000, 0, "f1d53e216c59e0d95abc7eb0e2b56a17f814219c99f4c7290b714a7c5079ad89"),
    (TaskKind.IMDB_RANDOM_LABELS, 6000, 1500, "a4a3987f797bd4d705f8607fa2cd7e1700f824de0f93ca0bff70d944b3fad9f0")])
def test_the_phase1_gate_draws_the_same_texts_and_labels(kind: TaskKind, n: int, offset: int, sha256: str) -> None:
    """The gate's selections hashed on main at a287935: a store re-judged from disk never re-draws, so this is the pin."""
    texts, labels = Task.of(kind).texts(n, 0, Split.TRAIN, offset)
    assert hashlib.sha256(json.dumps([texts, labels.tolist()]).encode()).hexdigest() == sha256
