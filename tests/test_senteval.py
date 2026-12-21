"""The SentEval probing tasks on COMPOSED files (no SentEval row is copied here: the data's licence is not stated), each
checked by a hash computed on the fly: the preregistered draw, the pins it refuses to break, and the store identity."""

from __future__ import annotations

import hashlib
import io
import os
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("datasets")  # tasks.py loads IMDb through it; the core CI job has neither

from tealeaves.adapters.revisions import Revisions
from tealeaves.adapters.tasks import SentEvalData, SentEvalFile, Split, Task, TaskKind


def _body(per_split: dict[str, int]) -> bytes:
    """Labels 9, 10, 11: sorted as strings "10" < "11" < "9", so "9" is label 2."""
    rows = [f"{split}\t{label}\t{split} {label} #{i}" for split, n in per_split.items() for i in range(n)
            for label in ("9", "10", "11")]
    rows.append("tr\t9\ta sentence\twith a tab")  # split on the first two tabs only
    return ("\n".join(rows) + "\n").encode()


@pytest.fixture
def composed(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Iterator[tuple[SentEvalData, bytes]]:
    """A 3-class `tree_depth` (composed) at 5 train, 2 dev and 4 test rows per label, served from a cache in tmp."""
    body = _body({"tr": 5, "va": 2, "te": 4})
    data = SentEvalData(commit="0" * 40, files={"tree_depth": SentEvalFile(
        sha256=hashlib.sha256(body).hexdigest(), classes=3, rows={"tr": 16, "va": 6, "te": 12})})
    monkeypatch.setenv("TEALEAVES_CACHE", str(tmp_path))
    monkeypatch.setattr(SentEvalData, "pinned", staticmethod(lambda: data))
    SentEvalData.rows.cache_clear()
    yield data, body
    SentEvalData.rows.cache_clear()


def _serve(monkeypatch: pytest.MonkeyPatch, body: bytes | None) -> list[str]:
    asked: list[str] = []

    def urlopen(url: str, timeout: float) -> io.BytesIO:
        asked.append(url)
        if body is None:
            raise OSError("offline")
        return io.BytesIO(body)

    monkeypatch.setattr("tealeaves.adapters.tasks.urllib.request.urlopen", urlopen)
    return asked


def _cached(data: SentEvalData, body: bytes) -> Path:
    path = Path(os.environ["TEALEAVES_CACHE"]) / "senteval" / data.commit / "tree_depth.txt"
    path.parent.mkdir(parents=True)
    path.write_bytes(body)
    return path


def test_the_draw_is_the_preregistered_one(composed: tuple[SentEvalData, bytes], monkeypatch: pytest.MonkeyPatch) -> None:
    data, body = composed
    _cached(data, body)
    texts, labels = Task.of(TaskKind.TREE_DEPTH).texts(6, 0, Split.TRAIN, 1)
    rows = [line.split("\t", 2) for line in body.decode().splitlines() if line.startswith("tr\t")]
    order = [rows[i] for i in np.random.default_rng(0).permutation(len(rows))]
    want = [t for label in ("10", "11", "9") for t in [t for s, lab, t in order if lab == label][1:3]]
    assert texts == want and labels.tolist() == [0, 0, 1, 1, 2, 2]
    assert all(t.split()[1] == {0: "10", 1: "11", 2: "9"}[y] for t, y in zip(texts, labels, strict=True)
               if t != "a sentence\twith a tab")


def test_train_and_test_read_their_own_split_and_dev_none(composed: tuple[SentEvalData, bytes]) -> None:
    _cached(*composed)
    task = Task.of(TaskKind.TREE_DEPTH)
    assert {t.split()[0] for t in task.texts(12, 0, Split.TEST, 0)[0]} == {"te"}
    assert {t.split()[0] for t in task.texts(15, 0, Split.TRAIN, 0)[0]} <= {"tr", "a"}


@pytest.mark.parametrize("n, offset, match", [(7, 0, "multiple of the 3 classes"), (0, 0, "multiple"),
                                              (15, 1, "offset 1 \\+ 5 does not fit")])
def test_a_draw_that_cannot_be_balanced_is_refused(composed: tuple[SentEvalData, bytes], n: int, offset: int,
                                                   match: str) -> None:
    _cached(*composed)
    with pytest.raises(ValueError, match=match):
        Task.of(TaskKind.TREE_DEPTH).texts(n, 0, Split.TEST if n == 15 else Split.TRAIN, offset)


def test_classes_come_from_the_declaration_and_the_file_must_agree(composed: tuple[SentEvalData, bytes],
                                                                  monkeypatch: pytest.MonkeyPatch) -> None:
    data, body = composed
    _cached(data, body)
    assert Task.of(TaskKind.TREE_DEPTH).classes() == 3
    four = data.model_copy(update={"files": {"tree_depth": data.files["tree_depth"].model_copy(update={"classes": 4})}})
    monkeypatch.setattr(SentEvalData, "pinned", staticmethod(lambda: four))
    with pytest.raises(ValueError, match="has 3 labels, pinned 4"):
        Task.of(TaskKind.TREE_DEPTH).texts(8, 0, Split.TRAIN, 0)


def test_a_file_with_other_row_counts_is_refused(composed: tuple[SentEvalData, bytes], monkeypatch: pytest.MonkeyPatch) -> None:
    data, body = composed
    _cached(data, body)
    moved = data.model_copy(update={"files": {"tree_depth": data.files["tree_depth"].model_copy(
        update={"rows": {"tr": 15, "va": 6, "te": 12}})}})
    monkeypatch.setattr(SentEvalData, "pinned", staticmethod(lambda: moved))
    with pytest.raises(ValueError, match="parsed to .* rows per split, pinned"):
        Task.of(TaskKind.TREE_DEPTH).texts(3, 0, Split.TRAIN, 0)


def test_a_cached_file_that_changed_is_refused(composed: tuple[SentEvalData, bytes]) -> None:
    data, body = composed
    _cached(data, body.replace(b"#0", b"#X"))
    with pytest.raises(ValueError, match="does not match its pinned SHA-256: delete it"):
        Task.of(TaskKind.TREE_DEPTH).texts(3, 0, Split.TRAIN, 0)


def test_a_missing_file_is_downloaded_once_at_the_pinned_commit(composed: tuple[SentEvalData, bytes],
                                                                monkeypatch: pytest.MonkeyPatch) -> None:
    data, body = composed
    asked = _serve(monkeypatch, body)
    Task.of(TaskKind.TREE_DEPTH).texts(3, 0, Split.TRAIN, 0)
    SentEvalData.rows.cache_clear()
    Task.of(TaskKind.TREE_DEPTH).texts(3, 0, Split.TRAIN, 0)
    assert asked == [f"https://raw.githubusercontent.com/facebookresearch/SentEval/{data.commit}/data/probing/tree_depth.txt"]


def test_a_download_that_differs_is_refused_and_not_cached(composed: tuple[SentEvalData, bytes],
                                                           monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    _serve(monkeypatch, composed[1] + b"tr\t9\tone more\n")
    with pytest.raises(ValueError, match="downloaded from .* does not match its pinned SHA-256"):
        Task.of(TaskKind.TREE_DEPTH).texts(3, 0, Split.TRAIN, 0)
    assert not list(tmp_path.rglob("*.txt"))


def test_offline_without_the_cache_is_refused_by_name(composed: tuple[SentEvalData, bytes],
                                                      monkeypatch: pytest.MonkeyPatch) -> None:
    _serve(monkeypatch, None)
    with pytest.raises(RuntimeError, match="tree_depth is not cached at .* could not be downloaded: offline"):
        Task.of(TaskKind.TREE_DEPTH).texts(3, 0, Split.TRAIN, 0)


def test_the_packaged_declaration_names_every_senteval_task_with_its_classes() -> None:
    data = SentEvalData.pinned()
    stems = {k.value for k in TaskKind if not k.value.startswith("imdb_")}
    assert set(data.files) == stems and {s: data.files[s].classes for s in ("sentence_length", "tree_depth",
                                                                            "top_constituents")} == {
        "sentence_length": 6, "tree_depth": 7, "top_constituents": 20}
    assert data.files["sentence_length"].rows == {"tr": 99996, "va": 9996, "te": 9996}


def test_a_stored_row_names_the_data_it_came_from() -> None:
    """An IMDb row names the dataset commit and the test reviews spent (only sentiment reads the test split); a SentEval
    row names its file."""
    pin = Revisions.dataset("stanfordnlp/imdb")
    assert {k: Task.of(k).identity() for k in TaskKind if k.value.startswith("imdb_")} == {
        TaskKind.IMDB_SENTIMENT: {"data": {"imdb": pin, "spent": 8000}},
        TaskKind.IMDB_CONTAINS_BAD: {"data": {"imdb": pin, "spent": 0}},
        TaskKind.IMDB_RANDOM_LABELS: {"data": {"imdb": pin, "spent": 0}}}
    found = Task.of(TaskKind.TOP_CONSTITUENTS).identity()["data"]
    assert isinstance(found, dict) and found["classes"] == 20 and found["senteval"] == SentEvalData.pinned().commit
    assert found["sha256"] == SentEvalData.pinned().files["top_constituents"].sha256
