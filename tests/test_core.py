"""One planted defect per rule of the verdict core."""

from __future__ import annotations

import subprocess
import sys

import numpy as np
import pytest
from pydantic import ValidationError

from tealeaves import NullTestKind, Preregistration, ProbeScores, Verdict, VerdictPolicy, judge
from tealeaves.core.gain import GainEstimate
from tealeaves.core.null_tests import BenjaminiHochberg, NullTest
from tealeaves.core.plugin import Plugin
from tealeaves.core.sanity import shuffle_sanity


def _scores(n_null: int = 20, layers: int = 4, texts: int = 200) -> ProbeScores:
    rng = np.random.default_rng(0)
    correct = rng.random((layers, texts)) < 0.8  # ~0.8 per layer, above every null at ~0.7
    return ProbeScores.from_arrays(null=rng.normal(0.7, 0.01, (n_null, layers)), correct=correct)


# ---- Preregistration refuses what it cannot place
@pytest.mark.parametrize("bad", [{"alpha": 1.5}, {"margin": -0.1}, {"n_boot": 0}, {"n_boot": 19}, {"seed": -1},
                                 {"null_test": "holm"}, {"n_shuffle": 0}, {"shuffle_tolerance": -0.1}, {"shuffle_tolerance": 0.5},
                                 {"typo_key": 1}])
def test_preregistration_refuses(rules: Preregistration, bad: dict) -> None:
    with pytest.raises(ValidationError):
        Preregistration.model_validate(rules.model_dump() | bad)


def test_preregistration_has_no_defaults(rules: Preregistration) -> None:
    with pytest.raises(ValidationError):
        Preregistration.model_validate({k: v for k, v in rules.model_dump().items() if k != "margin"})


def test_preregistration_unknown_file_and_frozen(rules: Preregistration) -> None:
    with pytest.raises(FileNotFoundError, match="no preregistration 'nope'"):
        Preregistration.load("nope")
    with pytest.raises(ValidationError):
        rules.alpha = 0.1  # type: ignore[misc]


# ---- ProbeScores refuses what no verdict can be built on
def test_probe_scores_refuses_ragged_shapes() -> None:
    ok = _scores().model_dump()
    with pytest.raises(ValidationError, match="every null row"):
        ProbeScores.model_validate(ok | {"null": ok["null"][:-1] + ((0.7,),)})
    with pytest.raises(ValidationError, match="conditional_correct needs 4 layers"):
        ProbeScores.model_validate(ok | {"conditional_correct": ok["correct"][:3]})
    with pytest.raises(ValidationError, match="same non-zero number of texts"):
        ProbeScores.model_validate(ok | {"correct": ok["correct"][:3] + (ok["correct"][3][:-1],)})
    with pytest.raises(ValidationError, match="same non-zero number of texts"):
        ProbeScores.model_validate(ok | {"correct": tuple(() for _ in ok["correct"])})
    with pytest.raises(ValidationError, match="conditional_correct needs the same"):
        ProbeScores.model_validate(ok | {"conditional_correct": tuple(r[:-1] for r in ok["correct"])})


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -0.1, 1.3])
def test_probe_scores_refuses_impossible_accuracies(bad: float) -> None:
    ok = _scores().model_dump()
    null = list(ok["null"])
    null[5] = (bad,) + null[5][1:]  # a failed null run, or a score that is not an accuracy
    with pytest.raises(ValidationError):
        ProbeScores.model_validate(ok | {"null": tuple(null)})


def test_probe_scores_needs_three_nulls() -> None:
    ok = _scores().model_dump()
    with pytest.raises(ValidationError):
        ProbeScores.model_validate(ok | {"null": ok["null"][:2]})  # leave-one-out needs two others
    ProbeScores.model_validate(ok | {"null": ok["null"][:3]})


def test_trained_accuracy_is_derived_from_correctness() -> None:
    correct = np.random.default_rng(1).random((3, 50)) < 0.8
    scores = ProbeScores.from_arrays(null=np.full((5, 3), 0.7), correct=correct)
    assert np.array_equal(scores.trained, correct.mean(1))


def test_from_arrays_keeps_every_value() -> None:
    rng = np.random.default_rng(1)
    correct = rng.random((3, 50)) < 0.8
    null = rng.uniform(0.6, 0.8, (5, 3))
    scores = ProbeScores.from_arrays(null=null, correct=correct, conditional_correct=~correct)
    assert np.array_equal(scores.null, null) and np.array_equal(scores.correct, correct)
    assert scores.conditional_correct is not None and np.array_equal(scores.conditional_correct, ~correct)


# ---- Plugin: each kind owns its registry
def test_plugin_kind_registers_refuses_duplicates_and_names_known_keys() -> None:
    class Shape(Plugin):
        pass

    class Square(Shape, key="square"):
        pass

    assert isinstance(Shape.of("square"), Square)
    with pytest.raises(ValueError, match="already registered"):
        type("Twin", (Shape,), {}, key="square")
    with pytest.raises(KeyError, match=r"known: \['square'\]"):
        Shape.of("circle")
    class Round(Shape):  # a keyless subclass is a new kind with its own registry
        pass

    assert Round._plugins is not Shape._plugins and NullTestKind.MAX_T not in Shape._plugins


# ---- test A
def test_mc_p_tie_counts_against_the_claim() -> None:
    null = np.array([0.5, 0.6, 0.7])
    mc_p = BenjaminiHochberg.mc_p
    assert mc_p(0.9, null) == 1 / 4 and mc_p(0.7, null) == 2 / 4 and mc_p(0.0, null) == 1.0


def test_bh_hand_computed() -> None:
    assert np.allclose(BenjaminiHochberg.adjust(np.array([0.01, 0.04, 0.03, 0.5])), [0.04, 0.05333, 0.05333, 0.5],
                       atol=1e-4)


def test_max_t_lone_real_layer_reaches_floor_where_bh_cannot() -> None:
    rng = np.random.default_rng(2)
    null = rng.normal(0.8, 0.01, size=(100, 13))
    null[:, 0] = 0.8  # every null copies layer 0, as under the blocks null
    trained = null.mean(0).copy()
    trained[7] += 0.08
    p = NullTest.of(NullTestKind.MAX_T).p_values(trained, null)
    assert p[7] == 1 / 101 and p[0] == 1.0 and (np.delete(p, [0, 7]) > 0.05).all()
    assert NullTest.of(NullTestKind.BH).p_values(trained, null)[7] > 0.05  # 13/101: the BH floor trap


def test_max_t_exact_tie_counts_against_the_claim() -> None:
    null = np.array([[-1.0], [0.0], [1.0]])  # mean 0, sd 1, so the trained z equals the top null's leave-one-out z
    trained = np.array([(1.0 - (-0.5)) / np.std([-1.0, 0.0], ddof=1)])
    assert NullTest.of(NullTestKind.MAX_T).p_values(trained, null)[0] == 2 / 4


def test_max_t_constant_nulls_beaten_is_not_dead() -> None:
    null = np.full((100, 2), 0.5)
    assert list(NullTest.of(NullTestKind.MAX_T).p_values(np.array([0.95, 0.5]), null)) == [1 / 101, 1.0]


def test_max_t_one_odd_null_among_equal_ones_lifts_nothing() -> None:
    null = np.full((100, 2), 0.5)
    null[:, 0] = np.random.default_rng(3).normal(0.5, 0.01, 100)
    null[0, 1] = 0.51
    assert NullTest.of(NullTestKind.MAX_T).p_values(np.array([0.9, 0.5]), null)[0] == 1 / 101


# ---- test B
def test_gain_margin_both_sides() -> None:
    half = np.r_[np.ones(2000, bool), np.zeros(2000, bool)]
    plus1 = half.copy()
    plus1[2000:2040] = True  # +1 point: inside the 2-point margin
    g = GainEstimate.bootstrap(np.vstack([half, np.ones(4000, bool), half, plus1]), 0.02, 0, 2000, 0)
    assert g.p_above[1] < 0.01 and g.p_below[1] > 0.99
    assert g.p_below[2] < 0.01 and g.p_above[2] > 0.99
    assert g.p_below[3] < 0.05 and g.p_above[3] > 0.5
    assert g.p_above[0] == g.p_below[0] == 1.0 and g.gain[0] == 0.0


def test_gain_on_the_margin_is_neither_adds_nor_no_gain() -> None:
    same = np.random.default_rng(4).random(300) < 0.7
    g = GainEstimate.bootstrap(np.vstack([same, same]), 0.0, 0, 500, 0)  # every resampled gain equals the margin
    assert g.p_above[1] == 1.0 and g.p_below[1] == 1.0


def test_gain_chunking_keeps_the_draws(monkeypatch: pytest.MonkeyPatch) -> None:
    correct = np.random.default_rng(3).random((3, 500)) < 0.7
    whole = GainEstimate.bootstrap(correct, 0.02, 0, 3000, 0)
    monkeypatch.setattr(GainEstimate, "chunk", 700)
    assert GainEstimate.bootstrap(correct, 0.02, 0, 3000, 0) == whole


# ---- verdict rules, in order
def test_verdict_order() -> None:
    verdict = VerdictPolicy.verdict
    assert verdict(0.2, 0.01, 0.9, 1 / 11, 0.05, False) is Verdict.UNDERPOWERED  # the floor alone decides
    assert verdict(0.2, 0.01, 0.9, 1 / 20, 0.05, False) is Verdict.UNDERPOWERED  # floor == alpha cannot pass
    assert verdict(0.2, 0.01, 0.9, 1 / 101, 0.05, False) is Verdict.DEAD_SALMON
    assert verdict(0.2, 0.01, 0.9, 1 / 101, 0.05, True) is Verdict.UNDERPOWERED  # above every null, lost to correction
    assert verdict(0.01, 0.01, 0.9, 1 / 101, 0.05, True) is Verdict.ADDS
    assert verdict(0.01, 0.01, 0.01, 1 / 101, 0.05, True) is Verdict.ADDS  # ADDS is tested before NO MEANINGFUL GAIN
    assert verdict(0.01, 0.6, 0.01, 1 / 101, 0.05, True) is Verdict.NO_MEANINGFUL_GAIN
    assert verdict(0.01, 0.3, 0.3, 1 / 101, 0.05, True) is Verdict.UNDETERMINED


@pytest.mark.parametrize("n_null", [10, 19])  # 19: the floor 1/20 equals alpha, so p < alpha can never happen
def test_too_few_nulls_are_underpowered_never_dead(n_null: int) -> None:
    scores = _scores(n_null=n_null)
    null = np.array(scores.null)
    null[0] = 0.99  # one null above the trained model everywhere: only the floor rule can say UNDERPOWERED
    verdicts = [v.verdict for v in judge(ProbeScores.from_arrays(null, np.array(scores.correct)))]
    assert verdicts[0] is Verdict.REFERENCE and set(verdicts[1:]) == {Verdict.UNDERPOWERED}


def test_twenty_nulls_can_pass() -> None:
    assert Verdict.UNDERPOWERED not in {v.verdict for v in judge(_scores(n_null=20))}


def test_bh_lone_layer_above_every_null_is_underpowered(rules: Preregistration) -> None:
    rng = np.random.default_rng(2)
    null = rng.normal(0.7, 0.01, (100, 13))
    correct = np.zeros((13, 1000), bool)
    for l in range(13):
        correct[l, : round(null[:, l].mean() * 1000)] = True  # at the null mean
    correct[7, :900] = True  # layer 7 far above every null
    bh = Preregistration.model_validate(rules.model_dump() | {"null_test": NullTestKind.BH})
    got = VerdictPolicy(bh).decide(ProbeScores.from_arrays(null, correct))
    assert got[7].nulls_at_or_above == 0 and got[7].p_null > 0.05 and got[7].verdict is Verdict.UNDERPOWERED


def test_layer_verdict_reports_floor_z_and_nulls_at_or_above() -> None:
    null = np.tile([[0.5], [0.6], [0.7], [0.8]], (1, 2))
    correct = np.zeros((2, 100), bool)
    correct[:, :70] = True  # 0.70 at both layers: two nulls at or above it
    v = judge(ProbeScores.from_arrays(null, correct))[1]
    assert (v.n_null, v.p_floor, v.nulls_at_or_above) == (4, 1 / 5, 2)
    assert v.z is not None and np.isclose(v.z, (0.7 - 0.65) / np.std([0.5, 0.6, 0.7, 0.8], ddof=1))
    assert judge(ProbeScores.from_arrays(np.full((4, 2), 0.5), correct))[1].z is None


@pytest.mark.parametrize("layer", [4, 9])
def test_reference_layer_must_exist(rules: Preregistration, layer: int) -> None:
    with pytest.raises(ValueError, match=f"reference layer {layer} not in a 4-layer model"):
        VerdictPolicy(Preregistration.model_validate(rules.model_dump() | {"reference_layer": layer})).decide(_scores())


# ---- layering: the core never loads torch
def test_import_loads_no_heavy_dependency() -> None:
    code = "import sys, tealeaves; print(sorted({'torch', 'sklearn', 'transformers'} & set(sys.modules)))"
    assert subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout.strip() == "[]"


# ---- review round 2: each test plants the defect it names
def test_from_arrays_refuses_probabilities_and_1d() -> None:
    rng = np.random.default_rng(0)
    with pytest.raises(ValidationError):  # 0.3 is a score, not "correct"; it must not read as True
        ProbeScores.from_arrays(np.full((5, 3), 0.5), rng.random((3, 50)))
    with pytest.raises(ValueError, match="null must be 2-D"):
        ProbeScores.from_arrays(np.full(5, 0.5), rng.random((3, 50)) < 0.5)


def test_plugin_refuses_abstract_and_direct_kinds() -> None:
    with pytest.raises(TypeError, match="p_values"):
        class Broken(NullTest, key="broken"):
            pass
    with pytest.raises(TypeError, match="not Plugin itself"):
        class Loose(Plugin, key="loose"):
            pass
    with pytest.raises(KeyError, match=r"known: \['max_t'\]"):  # a sibling's key is not offered as known
        type(NullTest.of(NullTestKind.MAX_T)).of(NullTestKind.BH)


def test_rounding_tie_counts_against_the_claim(rules: Preregistration) -> None:
    trained = 0.816  # Phase 0d blocks file: pretrained 0.8160000000000001 against nulls at 0.816
    tied = np.nextafter(trained, 0)
    assert BenjaminiHochberg.mc_p(trained, np.full(10, tied)) == 1.0
    rng = np.random.default_rng(1)
    null = rng.normal(0.6, 0.01, (20, 3))
    null[:, 2] = np.linspace(0.70, tied, 20)  # layer 2's best null ties the trained accuracy up to one ulp
    correct = np.stack([rng.random(1000) < a for a in (0.6, 0.6, 0.6)])
    correct[2, :816], correct[2, 816:] = True, False
    verdict = VerdictPolicy(rules).decide(ProbeScores.from_arrays(null, correct))[2]
    assert verdict.nulls_at_or_above == 1 and verdict.verdict is Verdict.DEAD_SALMON


def test_gain_exactly_on_the_margin_after_rounding_is_not_adds() -> None:
    correct = np.zeros((2, 50), dtype=bool)
    correct[1] = True  # every draw's gain is exactly 1.0; the margin sits one ulp below it
    for margin in (np.nextafter(1.0, 0), np.nextafter(1.0, 2)):  # a hair below, then above: a tie both times
        est = GainEstimate.bootstrap(correct, margin=float(margin), reference_layer=0, n_boot=1000, seed=0)
        assert est.p_above[1] == 1.0 and est.p_below[1] == 1.0


# ---- label-shuffle sanity: the probe must not fit permuted labels
def test_sanity_passes_shuffles_below_the_trained_model_around_chance() -> None:
    trained, shuffles = np.array([0.8, 0.9, 0.85]), np.random.default_rng(0).normal(0.5, 0.01, (100, 3))
    found = shuffle_sanity(trained, shuffles, 0.02, chance=0.5)
    assert found.passed and found.reached == () and found.n_shuffle == 100


def test_sanity_fails_where_a_shuffle_reaches_the_trained_model() -> None:
    trained, shuffles = np.array([0.8, 0.9, 0.85]), np.full((100, 3), 0.5)
    shuffles[7, 2] = 0.85  # a tie counts: Phase 0 asked for strictly below
    found = shuffle_sanity(trained, shuffles, 0.02, chance=0.5)
    assert not found.passed and found.reached == (2,)


def test_sanity_fails_when_the_shuffles_sit_off_chance() -> None:
    trained = np.array([0.9, 0.9])
    assert shuffle_sanity(trained, np.full((10, 2), 0.515), 0.02, chance=0.5).passed
    assert not shuffle_sanity(trained, np.full((10, 2), 0.53), 0.02, chance=0.5).passed
    assert not shuffle_sanity(trained, np.full((10, 2), 0.47), 0.02, chance=0.5).passed


def test_sanity_counts_the_shuffles_that_reach_each_layer() -> None:
    trained, shuffles = np.array([0.8, 0.9, 0.85]), np.full((100, 3), 0.5)
    shuffles[[7, 9], 2], shuffles[3, 0] = 0.9, 0.8
    found = shuffle_sanity(trained, shuffles, 0.02, chance=0.5)
    assert found.reach == (1, 0, 2) and found.reached == (0, 2)


def test_sanity_reads_chance_as_one_over_k_and_has_no_default() -> None:
    """20 classes: shuffles at 0.05 are at chance; the 0.5 that failed TopConst must fail it again if it comes back."""
    trained, shuffles = np.full(3, 0.8), np.random.default_rng(0).normal(0.05, 0.005, (100, 3))
    assert shuffle_sanity(trained, shuffles, 0.02, chance=1 / 20).passed
    assert not shuffle_sanity(trained, shuffles, 0.02, chance=0.5).passed
    with pytest.raises(TypeError, match="chance"):
        shuffle_sanity(trained, shuffles, 0.02)  # type: ignore[call-arg]
    for bad in (0.0, 1.0):
        with pytest.raises(ValueError, match="chance must be 1/k"):
            shuffle_sanity(trained, shuffles, 0.02, chance=bad)


def test_sanity_refuses_shuffles_of_another_shape() -> None:
    with pytest.raises(ValueError, match="do not match 3 layers"):
        shuffle_sanity(np.zeros(3), np.zeros((10, 2)), 0.02, chance=0.5)


@pytest.mark.parametrize("trained, shuffles", [(np.array([0.8, np.nan]), np.full((10, 2), 0.5)),
                                               (np.array([0.8, 0.8]), np.full((0, 2), 0.5)),
                                               (np.array([0.8, 0.8]), np.full((10, 2), np.nan))])
def test_sanity_refuses_nan_or_no_shuffles(trained: np.ndarray, shuffles: np.ndarray) -> None:
    with pytest.raises(ValueError, match="at least one shuffle and finite"):
        shuffle_sanity(trained, shuffles, 0.02, chance=0.5)
