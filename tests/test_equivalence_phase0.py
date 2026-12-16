"""Old == new: the frozen Phase 0 functions (studies/phase0/run.py) and the library, side by side on the saved Phase 0 results."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("torch")  # the Phase 0 script imports torch; core-only installs skip this file
import run as old  # studies/phase0/ (the frozen Phase 0 script) is on pytest's pythonpath (pyproject.toml)

from tealeaves import NullTestKind, Preregistration, ProbeScores, Verdict, VerdictPolicy
from tealeaves.core.null_tests import NullTest
from tealeaves.core.sanity import shuffle_sanity


def _accuracies(path: Path) -> dict[str, np.ndarray]:
    return {r["model"]: np.array(r["acc"]) for r in map(json.loads, path.read_text().splitlines())}


def _nulls(acc: dict[str, np.ndarray]) -> np.ndarray:
    return np.array([a for k, a in acc.items() if k.startswith("random_")])


def test_phase0g_verdicts_identical(rules: Preregistration, results: Path, model: str) -> None:
    stem = f"phase0g_holdout_{model}_review_test_o5000_n6000_len512_scale_C0.01_s0"
    acc, correct = _accuracies(results / "holdout" / f"{stem}.jsonl"), np.load(results / "holdout" / f"{stem}.npz")["correct"]
    null = _nulls(acc)
    # old side, exactly as report_holdout computes it
    p_a, g = old.max_t(acc["pretrained"], null), old.gain_test(correct)
    p_above, p_below = (np.r_[1.0, old.bh_adjust(np.array(g[k][1:]))] for k in ("p_above", "p_below"))
    want = ["reference"] + [old.verdict_g(p_a[l], p_above[l], p_below[l], 1 / (len(null) + 1)) for l in range(1, 13)]

    got = VerdictPolicy(rules).decide(ProbeScores.from_arrays(null, correct))
    assert len(null) == 100 and [str(v.verdict) for v in got] == want
    for field, old_values in (("accuracy", acc["pretrained"]), ("p_null", p_a), ("gain", g["gain"]),
                              ("ci_low", g["ci_lo"]), ("ci_high", g["ci_hi"]), ("p_above", p_above),
                              ("p_below", p_below)):
        assert np.array_equal([getattr(v, field) for v in got], old_values), field


def test_bh_null_test_identical(results: Path) -> None:
    acc = _accuracies(results / "holdout" / "phase0g_holdout_gpt2_review_test_o5000_n6000_len512_scale_C0.01_s0.jsonl")
    null = _nulls(acc)
    want = old.bh_adjust(np.array([old.mc_p_value(acc["pretrained"][l], null[:, l]) for l in range(13)]))
    assert np.array_equal(NullTest.of(NullTestKind.BH).p_values(acc["pretrained"], null), want)


def test_phase0d_conditional_gain_identical(rules: Preregistration, results: Path, model: str) -> None:
    run = np.load(results / "gain" / f"phase0c_gain_{model}_review_test_n1000_len512_scale_C0.01_s0.npz")
    null = _nulls(_accuracies(results / "blocks" / f"phase0_blocks_{model}_review_test_n1000_len512_scale_C0.01_s0.jsonl"))
    got = VerdictPolicy(rules).decide(ProbeScores.from_arrays(null, run["correct"], run["cond"]))
    conditional = [v.conditional_gain for v in got]
    assert all(g is not None for g in conditional)
    assert np.array_equal(np.array(conditional, dtype=float), old.gain_test(run["cond"])["gain"])
    assert got[0].verdict is Verdict.REFERENCE


@pytest.mark.parametrize("window", ["test_o5000_n6000", "train_o500_n2000"])
def test_label_shuffle_sanity_identical(rules: Preregistration, results: Path, model: str, window: str) -> None:
    """report_holdout's rule, on the 100 shuffles saved beside every 0g cell."""
    acc = _accuracies(results / "holdout" / f"phase0g_holdout_{model}_review_{window}_len512_scale_C0.01_s0.jsonl")
    obs, shuf = acc["pretrained"], np.array([a for k, a in acc.items() if k.startswith("shuffle_")])
    assert shuffle_sanity(obs, shuf, rules.shuffle_tolerance, chance=0.5).n_shuffle == rules.n_shuffle == 100
    reach, off = shuf.copy(), shuf + 0.03  # every saved cell passes, so plant the two ways to fail
    reach[0, 5] = obs[5]
    for s, passes in ((shuf, True), (reach, False), (off, False)):
        found = shuffle_sanity(obs, s, rules.shuffle_tolerance, chance=0.5)
        assert found.passed == bool((s < obs).all() and abs(s.mean() - 0.5) <= 0.02) == passes
    found = shuffle_sanity(obs, shuf, rules.shuffle_tolerance, chance=0.5)
    assert (found.mean, found.max) == (shuf.mean(), shuf.max())
