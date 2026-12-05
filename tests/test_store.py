"""The row store, driven by plain row functions (no torch, runs on every Python in CI): resume, tears, identity."""

from __future__ import annotations

import json
import signal
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest

from tealeaves import Preregistration
from tealeaves.runner.store import RowStore


def _row(name: str) -> np.ndarray:
    return np.array([0.5, int(name) / 100])


def test_a_killed_run_resumes_in_a_fresh_process_measuring_only_the_rows_it_lacks(tmp_path: Path) -> None:
    """A real SIGKILL while row 3 is being measured; the handshake file says when, so no sleep guesses it."""
    script = f"""
import sys, time, numpy as np
from pathlib import Path
from tealeaves.runner.store import RowStore
root, kill_at = Path({str(tmp_path)!r}), sys.argv[1]
def measure(name):
    with (root / "measured.log").open("a") as fh:
        fh.write(name + "\\n")
    if name == kill_at:
        (root / "inside").write_text(name)
        time.sleep(60)
    return np.array([0.5, int(name) / 100])
RowStore(root / "rows", "m", {{"claim": "x"}}).fill([str(i) for i in range(6)], measure)
"""
    child = subprocess.Popen([sys.executable, "-c", script, "3"])
    deadline = time.monotonic() + 30
    while not (tmp_path / "inside").exists():
        assert time.monotonic() < deadline and child.poll() is None, "the child never reached row 3"
        time.sleep(0.05)
    child.send_signal(signal.SIGKILL)
    child.wait()
    subprocess.run([sys.executable, "-c", script, "none"], check=True)  # a fresh process resumes
    assert (tmp_path / "measured.log").read_text().split() == ["0", "1", "2", "3", "3", "4", "5"]
    store = RowStore(tmp_path / "rows", "m", {"claim": "x"})
    assert np.array_equal(store.null(6), np.array([_row(str(i)) for i in range(6)]))


def test_a_torn_last_line_is_cut_and_its_row_measured_again(tmp_path: Path) -> None:
    store = RowStore(tmp_path, "m", {"claim": "x"})
    store.fill(["0", "1"], _row)
    with store.path.open("a") as fh:
        fh.write('{"row": "2", "ac')  # the crash came mid-write
    again = RowStore(tmp_path, "m", {"claim": "x"})
    assert sorted(again.rows()) == ["0", "1"]
    measured: list[str] = []
    again.fill(["0", "1", "2"], lambda n: (measured.append(n), _row(n))[1])
    assert measured == ["2"] and np.array_equal(again.null(3), np.array([_row(str(i)) for i in range(3)]))


def test_a_broken_line_before_the_last_is_refused(tmp_path: Path) -> None:
    store = RowStore(tmp_path, "m", {"claim": "x"})
    store.fill(["0", "1"], _row)
    lines = store.path.read_text().splitlines()
    store.path.write_text("\n".join([lines[0], lines[1][:-3], lines[2]]) + "\n")
    with pytest.raises(ValueError, match="broken line before its last"):
        RowStore(tmp_path, "m", {"claim": "x"}).rows()


def test_identities_never_share_rows_a_then_b_then_a(tmp_path: Path) -> None:
    a = RowStore(tmp_path, "m", {"claim": "a"})
    a.fill(["0"], _row)
    b = RowStore(tmp_path, "m", {"claim": "b"})
    assert b.path != a.path and b.rows() == {}
    b.fill(["0"], lambda n: np.array([0.9, 0.9]))
    assert np.array_equal(RowStore(tmp_path, "m", {"claim": "a"}).null(1), [_row("0")])


def test_a_store_that_holds_another_identity_is_refused(tmp_path: Path) -> None:
    store = RowStore(tmp_path, "m", {"claim": "a"})
    store.path.write_text(json.dumps({"identity": {"claim": "b"}}) + "\n")
    with pytest.raises(ValueError, match="holds another identity"):
        RowStore(tmp_path, "m", {"claim": "a"})


def test_judged_at_b_the_store_gives_exactly_nulls_0_to_b_minus_1(tmp_path: Path) -> None:
    store = RowStore(tmp_path, "m", {"claim": "x"})
    store.fill([str(i) for i in (4, 0, 2, 1, 3)], _row)  # stored out of order
    assert np.array_equal(store.null(3), np.array([_row(str(i)) for i in range(3)]))
    with pytest.raises(ValueError, match="lacks 1 of nulls 0..5, first 5"):
        store.null(6)


def test_trained_correctness_counts_only_once_its_row_is_written(tmp_path: Path) -> None:
    store = RowStore(tmp_path, "m", {"claim": "x"})
    correct = np.array([[True, False, True], [False, False, True]])
    store.keep(correct)  # the crash came between the file and its row
    with pytest.raises(KeyError, match="no trained row yet"):
        store.correct()
    store.add("trained", correct.mean(1))
    assert np.array_equal(RowStore(tmp_path, "m", {"claim": "x"}).correct(), correct)


def test_preregistration_owns_b_and_refuses_fewer_than_3_nulls(rules: Preregistration) -> None:
    assert rules.n_null == 100  # phase0g's frozen B
    assert Preregistration.model_validate(rules.model_dump() | {"n_null": 10}).n_null == 10  # floor >= alpha: UNDERPOWERED, loadable
    with pytest.raises(ValueError, match="greater than or equal to 3"):
        Preregistration.model_validate(rules.model_dump() | {"n_null": 2})
