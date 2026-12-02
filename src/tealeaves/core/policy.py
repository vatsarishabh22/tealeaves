"""Combines test A and test B into one verdict per layer, under one preregistration."""

from __future__ import annotations

import numpy as np

from tealeaves.core.contracts import LayerVerdict, Preregistration, ProbeScores, Verdict
from tealeaves.core.gain import GainEstimate
from tealeaves.core.null_tests import NullTest


class VerdictPolicy:
    def __init__(self, preregistration: Preregistration) -> None:
        self._rules = preregistration
        self._null_test = NullTest.of(preregistration.null_test)

    @staticmethod
    def verdict(p_null: float, p_above: float, p_below: float, p_floor: float, alpha: float,
                beats_every_null: bool) -> Verdict:
        """Preregistered rule order. Rule 3: a test that can never pass, or a layer above every null that fails
        only after the multi-layer correction, is UNDERPOWERED, never DEAD SALMON."""
        if p_floor >= alpha:
            return Verdict.UNDERPOWERED
        if p_null >= alpha:
            return Verdict.UNDERPOWERED if beats_every_null else Verdict.DEAD_SALMON
        if p_above < alpha:
            return Verdict.ADDS
        if p_below < alpha:
            return Verdict.NO_MEANINGFUL_GAIN
        return Verdict.UNDETERMINED

    def decide(self, scores: ProbeScores) -> tuple[LayerVerdict, ...]:
        r = self._rules
        if r.reference_layer >= len(scores.trained):
            raise ValueError(f"reference layer {r.reference_layer} not in a {len(scores.trained)}-layer model")
        trained, null = scores.trained, np.array(scores.null)
        p_null = self._null_test.p_values(trained, null)
        at_or_above = (null >= trained - NullTest.flat).sum(0)  # a tie, rounding included, counts against the claim
        spread = null.std(0, ddof=1)
        gain = GainEstimate.bootstrap(np.array(scores.correct), r.margin, r.reference_layer, r.n_boot, r.seed)
        conditional = (None if scores.conditional_correct is None else
                       GainEstimate.bootstrap(np.array(scores.conditional_correct), r.margin, r.reference_layer, r.n_boot, r.seed))
        p_floor = 1 / (len(null) + 1)
        return tuple(
            LayerVerdict(
                layer=l, accuracy=trained[l], n_null=len(null), p_floor=p_floor,
                z=float((trained[l] - null[:, l].mean()) / spread[l]) if spread[l] > NullTest.flat else None,
                nulls_at_or_above=int(at_or_above[l]), p_null=p_null[l], gain=gain.gain[l], ci_low=gain.ci_low[l],
                ci_high=gain.ci_high[l], p_above=gain.p_above[l], p_below=gain.p_below[l],
                conditional_gain=None if conditional is None else conditional.gain[l],
                verdict=(Verdict.REFERENCE if l == r.reference_layer
                         else self.verdict(p_null[l], gain.p_above[l], gain.p_below[l], p_floor, r.alpha,
                                           beats_every_null=bool(at_or_above[l] == 0))))
            for l in range(len(trained)))


def judge(scores: ProbeScores, preregistration: str = "phase0g") -> tuple[LayerVerdict, ...]:
    """Public entry point for users who bring their own scores."""
    return VerdictPolicy(Preregistration.load(preregistration)).decide(scores)
