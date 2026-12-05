"""`check` reproduces the Phase 0g rehearsal (train split, 1000 design, 2000 eval, B=20) row for row on BERT.
Needs the models and data: `pytest -m models` (~25 min on a Mac GPU)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("torch")

import run as old

from tealeaves import Preregistration
from tealeaves.adapters.models import ModelAdapter
from tealeaves.adapters.nulls import NullKind
from tealeaves.adapters.probes import LinearSettings
from tealeaves.adapters.tasks import Split, TaskKind
from tealeaves.runner.check import CheckResult, Claim, TextSelection, check

pytestmark = [pytest.mark.models, pytest.mark.skipif(ModelAdapter.device() != "mps",
                                                    reason="the rehearsal rows were measured on Apple's GPU")]


@pytest.fixture(scope="module")
def rehearsal(tmp_path_factory: pytest.TempPathFactory) -> tuple[CheckResult, Path, Claim, Preregistration]:
    claim = Claim(adapter=ModelAdapter(name="bert-base-uncased", max_len=512), task=TaskKind.IMDB_SENTIMENT,
                  design=TextSelection(n=1000, seed=0, split=Split.TRAIN, offset=0),
                  evaluation=TextSelection(n=2000, seed=0, split=Split.TRAIN, offset=500),
                  probe=LinearSettings(C=0.01, scaler=True), null=NullKind.BLOCKS)
    rules = Preregistration.model_validate(Preregistration.load("phase0g").model_dump() | {"n_null": 20})  # its frozen B
    root = tmp_path_factory.mktemp("store")
    return check(claim, rules, root), root, claim, rules


def _saved(results: Path) -> tuple[dict[str, np.ndarray], np.ndarray]:
    stem = f"{results}/holdout/phase0g_holdout_bert-base-uncased_review_train_o500_n2000_len512_scale_C0.01_s0"
    rows = {r["model"]: np.array(r["acc"]) for r in map(json.loads, Path(f"{stem}.jsonl").read_text().splitlines())}
    return rows, np.load(f"{stem}.npz")["correct"]  # f-strings: with_suffix would read ".01_s0" as the suffix


def test_check_reproduces_every_rehearsal_row(rehearsal: tuple[CheckResult, Path, Claim, Preregistration],
                                              results: Path) -> None:
    got, root, _, _ = rehearsal
    saved, correct = _saved(results)
    rows = {r["row"]: np.array(r["acc"]) for r in map(json.loads, (root / got.store).read_text().splitlines()[1:])}
    assert np.array_equal(rows["trained"], saved["pretrained"])
    assert np.array_equal(np.load((root / got.store).with_suffix(".npy")), correct)
    assert [i for i in range(20) if not np.array_equal(rows[str(i)], saved[f"random_{i:03d}"])] == []


def test_verdicts_match_phase0_except_rule_3_which_phase0_lacked(
        rehearsal: tuple[CheckResult, Path, Claim, Preregistration], results: Path) -> None:
    """Phase 0's verdict_g calls a layer above every null DEAD SALMON when max-T fails; rule 3 says UNDERPOWERED."""
    got, _, _, rules = rehearsal
    saved, correct = _saved(results)
    null = np.array([saved[f"random_{i:03d}"] for i in range(20)])
    p_a, g = old.max_t(saved["pretrained"], null), old.gain_test(correct)
    p_above, p_below = (np.r_[1.0, old.bh_adjust(np.array(g[k][1:]))] for k in ("p_above", "p_below"))
    want = ["reference"] + [old.verdict_g(p_a[l], p_above[l], p_below[l], 1 / 21) for l in range(1, 13)]
    assert [l for l, v in enumerate(got.verdicts) if str(v.verdict) != want[l]] == [4]
    four = got.verdicts[4]
    assert (str(four.verdict), want[4], four.nulls_at_or_above) == ("UNDERPOWERED", "DEAD SALMON", 0)
    assert four.p_null > rules.alpha  # 0.143: above all 20 nulls, failed only after the correction


def test_another_margin_judges_the_stored_rows_without_a_forward_pass(
        rehearsal: tuple[CheckResult, Path, Claim, Preregistration], monkeypatch: pytest.MonkeyPatch) -> None:
    first, root, claim, rules = rehearsal
    monkeypatch.setattr(ModelAdapter, "features", lambda *a: pytest.fail("a stored row was measured again"))
    again = check(claim, Preregistration.model_validate(rules.model_dump() | {"margin": 0.05}), root)
    assert again.store == first.store and [v.gain for v in again.verdicts] == [v.gain for v in first.verdicts]
