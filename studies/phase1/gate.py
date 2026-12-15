"""Phase 1 gate: a known-real claim passes, two planted fakes are caught, too few nulls say UNDERPOWERED,
and the fast forward mode keeps check 1's per-text results. Runs resume from the stores in studies/phase1/stores/.
`--n-null` sets the blocks nulls only: the two label-shuffle runs always measure all `n_shuffle` (100) shuffles.
On macOS, run heavy jobs capped and low priority (`taskpolicy` is macOS-only; elsewhere drop it):

    HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2 taskpolicy -b nice -n 19 .venv/bin/python studies/phase1/gate.py --n-null 10
    ... --n-null 20    # optional looks at 20, 30, ... 90; every store resumes, nothing re-measured
    ... --n-null 100   # resumes each store to B=100, then the pass/fail table
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch
from transformers import BatchEncoding

from tealeaves import Preregistration, Verdict
from tealeaves.adapters.models import Forward, ModelAdapter
from tealeaves.adapters.nulls import NullKind, NullModel
from tealeaves.adapters.probes import LinearSettings
from tealeaves.adapters.tasks import Split, TaskKind
from tealeaves.runner.check import CheckResult, Claim, SanityResult, Shared, TextSelection, check, sanity


def claims() -> dict[str, Claim]:
    """Run order: check 1 padded first, the reference every fast run is compared with."""
    def claim(task: TaskKind, null: NullKind, forward: Forward) -> Claim:
        return Claim(adapter=ModelAdapter(name="bert-base-uncased", max_len=512, forward=forward), task=task,
                     design=TextSelection(n=1000, seed=0, split=Split.TRAIN, offset=0),
                     evaluation=TextSelection(n=6000, seed=0, split=Split.TRAIN, offset=1500),
                     probe=LinearSettings(C=0.01, scaler=True), null=null, shared=Shared.DROP)
    real, bad, rand = TaskKind.IMDB_SENTIMENT, TaskKind.IMDB_CONTAINS_BAD, TaskKind.IMDB_RANDOM_LABELS
    blocks, shuffle, padded, fast = NullKind.BLOCKS, NullKind.LABEL_SHUFFLE, Forward.PADDED, Forward.BUCKETED_FP16
    return {"real": claim(real, blocks, padded), "real_shuffle": claim(real, shuffle, padded),
            "bad": claim(bad, blocks, fast), "random": claim(rand, blocks, fast),
            "random_shuffle": claim(rand, shuffle, fast), "real_fast": claim(real, blocks, fast)}


def cooled(conf: Path) -> None:
    """Laptop cooling for long runs: before each batch the model rests in proportion to the previous batch's time, at
    the "<run s> <pause s>" duty in `conf`, re-read every batch ("9 1" = 90% GPU, "10 0" = no rest). Timing only:
    the same batches are computed, so every row is unchanged. SIGSTOP from outside did not pause an MPS run here."""
    features = ModelAdapter.features

    def rested(self: ModelAdapter, model: torch.nn.Module, enc: BatchEncoding) -> np.ndarray:
        last: list[float] = []

        def rest(module: torch.nn.Module, args: tuple[object, ...], kwargs: dict[str, object]) -> None:
            if last:
                try:
                    run, pause = (float(x) for x in conf.read_text().split())
                    if not (run > 0 and 0 <= pause < float("inf")):
                        raise ValueError(conf)
                except (OSError, ValueError):  # no or broken duty file ("0 1", a negative pause): no rest
                    run, pause = 1.0, 0.0
                time.sleep((time.monotonic() - last[0]) * pause / run)
            last[:] = [time.monotonic()]

        handle = model.register_forward_pre_hook(rest, with_kwargs=True)
        try:
            return features(self, model, enc)
        finally:
            handle.remove()

    ModelAdapter.features = rested  # this study process only; the library is untouched


def rules(n_null: int) -> Preregistration:
    return Preregistration.model_validate(Preregistration.load("phase0g").model_dump() | {"n_null": n_null})


def run(name: str, claim: Claim, n_null: int, root: Path) -> CheckResult | SanityResult:
    t0 = time.time()
    found = sanity(claim, rules(n_null), root) if NullModel.of(claim.null).sanity else check(claim, rules(n_null), root)
    print(f"\n== {name} ({claim.task}, {claim.null}, {claim.adapter.forward}): store {found.store}, "
          f"{found.dropped} eval texts dropped, {time.time() - t0:.0f}s", flush=True)
    if isinstance(found, SanityResult):
        s = found.sanity
        print(f"label shuffle ({s.n_shuffle}): mean {s.mean:.3f}, max {s.max:.3f}, reached at layers {list(s.reached)} "
              f"-> {'PASS' if s.passed else 'FAIL'}")
    else:
        print(f"p-floor {found.verdicts[0].p_floor:.4f} (B={found.preregistration.n_null})")
        print(f"{'layer':>5} {'acc':>6} {'>=':>4} {'z':>6} {'p_null':>7} {'gain':>7} {'95% CI':>17}  verdict")
        for v in found.verdicts:
            z = "-" if v.z is None else f"{v.z:+.1f}"  # no z when every null scores the same
            print(f"{v.layer:>5} {v.accuracy:>6.3f} {v.nulls_at_or_above:>4} {z:>6} {v.p_null:>7.4f} {v.gain:>+7.3f} "
                  f"[{v.ci_low:+.3f}, {v.ci_high:+.3f}]  {v.verdict}")
    return found


def adds(result: CheckResult | SanityResult) -> list[int]:
    assert isinstance(result, CheckResult)
    return [v.layer for v in result.verdicts if v.verdict is Verdict.ADDS]


def criteria(found: dict[str, CheckResult | SanityResult], root: Path) -> list[tuple[str, bool, str]]:
    """The pass criteria, fixed before the runs (studies/phase1/README.md)."""
    ten = check(claims()["real"], rules(10), root)  # check 1's store, first 10 nulls: measures nothing
    four = [str(v.verdict) for v in ten.verdicts]
    real, fast, rs, ns = found["real"], found["real_fast"], found["real_shuffle"], found["random_shuffle"]
    assert isinstance(real, CheckResult) and isinstance(fast, CheckResult)
    assert isinstance(rs, SanityResult) and isinstance(ns, SanityResult)
    flips = (np.load((root / real.store).with_suffix(".npy")) != np.load((root / fast.store).with_suffix(".npy"))).sum(1)
    changed = [v.layer for v, w in zip(real.verdicts, fast.verdicts, strict=True) if v.verdict != w.verdict]
    return [
        ("known-real: L8-12 ADDS, shuffle PASS", set(range(8, 13)) <= set(adds(real)) and rs.sanity.passed,
         f"ADDS at {adds(real)}, shuffle {'PASS' if rs.sanity.passed else 'FAIL'}"),
        ("fake 1 (contains bad): no ADDS", not adds(found["bad"]), f"ADDS at {adds(found['bad'])}"),
        ("fake 2 (random labels): no ADDS, shuffle FAIL by reach", not adds(found["random"]) and not ns.sanity.passed
         and bool(ns.sanity.reached), f"ADDS at {adds(found['random'])}, shuffle reached at {list(ns.sanity.reached)}"),
        ("underpowered: B=10 all UNDERPOWERED", four == ["reference"] + ["UNDERPOWERED"] * 12, ", ".join(four)),
        ("fast mode: <= 12 flips per layer, same verdicts", int(flips.max()) <= 12 and not changed,
         f"flips per layer {flips.tolist()}, verdicts changed at {changed}"),
    ]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n-null", type=int, choices=range(10, 101, 10), required=True)
    ap.add_argument("--root", type=Path, default=Path(__file__).parent / "stores")
    ap.add_argument("--cool", type=Path, help="duty file for laptop cooling, see cooled()")
    args = ap.parse_args()
    if args.cool:
        cooled(args.cool)
    found = {name: run(name, claim, args.n_null, args.root) for name, claim in claims().items()}
    if args.n_null == 100:
        print("\n== Phase 1 gate")
        results = criteria(found, args.root)
        for name, ok, detail in results:
            print(f"{'PASS' if ok else 'FAIL'}  {name}: {detail}")
        print(f"gate {'MET' if all(ok for _, ok, _ in results) else 'NOT MET: stop, report to the owner'}")


if __name__ == "__main__":
    main()
