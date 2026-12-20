"""Phase 2 audit, measuring: Jawahar et al.'s 9 SentEval claims on BERT (README.md), each against 100
blocks nulls and 100 label shuffles, then the fast-mode check (Tense on BERT in `bucketed_fp16`). Every store resumes,
so a stopped run is restarted with the same command. On macOS:

    HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2 nice -n 19 .venv/bin/python studies/phase2/audit.py --cool <file>

Not `taskpolicy -b`: the background tier stretches each cooling rest to about 100 ms and halved the pace here.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

from tealeaves import Preregistration, ProbeScores, Verdict, judge
from tealeaves.adapters.models import Forward, ModelAdapter
from tealeaves.adapters.nulls import NullKind
from tealeaves.adapters.probes import LinearSettings
from tealeaves.adapters.tasks import Split, Task, TaskKind
from tealeaves.core.contracts import LayerVerdict
from tealeaves.runner.check import Claim, Shared, TextSelection, check, sanity

sys.path.insert(0, str(Path(__file__).parents[1]))  # studies/, for the shared cooling
from cooling import cooled


def tasks() -> tuple[TaskKind, ...]:
    """Claims 1-9, in the preregistration's order. On BERT only: Jawahar et al. studied BERT (README, deviations)."""
    return (TaskKind.SENTENCE_LENGTH, TaskKind.TREE_DEPTH, TaskKind.TOP_CONSTITUENTS, TaskKind.BIGRAM_SHIFT,
            TaskKind.PAST_PRESENT, TaskKind.SUBJ_NUMBER, TaskKind.OBJ_NUMBER, TaskKind.ODD_MAN_OUT,
            TaskKind.COORDINATION_INVERSION)


def claim(task: TaskKind, null: NullKind, forward: Forward = Forward.PADDED) -> Claim:
    """5,040 design texts from `tr`, 6,000 eval texts from `te` (TreeDepth 4,830: all of its smallest test class)."""
    return Claim(adapter=ModelAdapter(name="bert-base-uncased", max_len=128, forward=forward), task=task,
                 design=TextSelection(n=5040, seed=0, split=Split.TRAIN, offset=0),
                 evaluation=TextSelection(n=4830 if task is TaskKind.TREE_DEPTH else 6000, seed=0, split=Split.TEST,
                                          offset=0),
                 probe=LinearSettings(C=0.01, scaler=True), null=null, shared=Shared.DROP)


def fast_mode(exact: np.ndarray, fast: np.ndarray, before: tuple[LayerVerdict, ...], after: tuple[LayerVerdict, ...]
              ) -> tuple[bool, str]:
    """Preregistered reading 7: holds if at most 12 of the 6,000 texts flip per layer and no verdict changes. How far
    the p-values move is printed, not judged."""
    assert exact.shape == fast.shape, f"exact {exact.shape} vs fast {fast.shape}: not the same texts"
    flips = (exact != fast).sum(1)
    pairs = list(zip(before, after, strict=True))
    changed = [v.layer for v, w in pairs if v.verdict != w.verdict]
    a = max(abs(v.p_null - w.p_null) for v, w in pairs)
    b = max(abs(getattr(v, p) - getattr(w, p)) for v, w in pairs for p in ("p_above", "p_below"))
    return int(flips.max()) <= 12 and not changed, (f"flips per layer {flips.tolist()} (limit 12), verdicts changed at "
                                                    f"{changed}, largest p-value move: test A {a:.4f}, test B {b:.4f}")


def selftest() -> None:
    """fast_mode on planted results: identical ones hold; 13 flips in one layer, or one changed verdict, fail."""
    rng = np.random.default_rng(0)
    correct = rng.random((13, 6000)) < np.linspace(0.6, 0.9, 13)[:, None]
    verdicts = judge(ProbeScores.from_arrays(rng.uniform(0.55, 0.65, (100, 13)), correct))
    assert fast_mode(correct, correct.copy(), verdicts, verdicts)[0]
    flipped = correct.copy()
    flipped[5, :13] ^= True
    assert not fast_mode(correct, flipped, verdicts, verdicts)[0]
    other = Verdict.DEAD_SALMON if verdicts[7].verdict is not Verdict.DEAD_SALMON else Verdict.ADDS
    assert not fast_mode(correct, correct, verdicts, (*verdicts[:7], verdicts[7].model_copy(update={"verdict": other}),
                                                      *verdicts[8:]))[0]


def preflight() -> None:
    """Every file and model loads before the first row: an offline night must fail at once, not after BERT."""
    if ModelAdapter.device() == "cpu":  # the last step, the fast-mode check, runs only on a GPU
        raise RuntimeError("no GPU: bucketed_fp16 (the fast-mode check) would fail after the 9 exact claims")
    for task in tasks():
        c = claim(task, NullKind.BLOCKS)
        for s in (c.design, c.evaluation):
            Task.of(task).texts(s.n, s.seed, s.split, s.offset)
    adapter = claim(TaskKind.SENTENCE_LENGTH, NullKind.BLOCKS).adapter
    adapter.trained()
    adapter.tokenize(["preflight"])  # the tokenizer is a separate download from the weights
    print("preflight: 9 files and BERT load", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, default=Path(__file__).parent / "stores")
    ap.add_argument("--cool", type=Path, help="duty file for laptop cooling, see studies/cooling.py")
    args = ap.parse_args()
    if args.cool:
        cooled(args.cool)
    selftest()
    preflight()
    rules = Preregistration.load("phase0g")
    credited = {Verdict.ADDS, Verdict.NO_MEANINGFUL_GAIN, Verdict.UNDETERMINED}  # a shuffle reach voids these (item 5)
    for i, task in enumerate(tasks(), 1):
        t0 = time.time()
        found = check(claim(task, NullKind.BLOCKS), rules, args.root)
        print(f"\n== {i}/{len(tasks())} bert-base-uncased {task}: store {found.store}, {found.dropped} eval texts dropped, "
              f"{time.time() - t0:.0f}s", flush=True)
        print(f"p-floor {found.verdicts[0].p_floor:.4f} (B={rules.n_null})")
        for v in found.verdicts:
            z = "-" if v.z is None else f"{v.z:+.1f}"  # no z when every null scores the same
            print(f"{v.layer:>5} {v.accuracy:>6.3f} {v.nulls_at_or_above:>4} {z:>6} {v.p_null:>7.4f} {v.gain:>+7.3f}  "
                  f"{v.verdict}")
        t0 = time.time()
        s = sanity(claim(task, NullKind.LABEL_SHUFFLE), rules, args.root)
        void = [v.layer for v in found.verdicts if v.verdict in credited and s.sanity.reach[v.layer]]
        print(f"label shuffle ({s.sanity.n_shuffle}): mean {s.sanity.mean:.3f}, reach {list(s.sanity.reach)}, "
              f"void at credited layers {void}, store {s.store}, {time.time() - t0:.0f}s", flush=True)
    t0 = time.time()
    fast = check(claim(TaskKind.PAST_PRESENT, NullKind.BLOCKS, Forward.BUCKETED_FP16), rules, args.root)
    print(f"\n== fast mode: bert-base-uncased past_present bucketed_fp16, store {fast.store}, {time.time() - t0:.0f}s", flush=True)
    exact = check(claim(TaskKind.PAST_PRESENT, NullKind.BLOCKS), rules, args.root)
    assert exact.dropped == fast.dropped, f"exact dropped {exact.dropped} texts, fast {fast.dropped}"
    held, line = fast_mode(np.load((args.root / exact.store).with_suffix(".npy")),
                           np.load((args.root / fast.store).with_suffix(".npy")), exact.verdicts, fast.verdicts)
    print(f"{'PASS' if held else 'FAIL'}  fast mode: {line}", flush=True)
    print(f"\naudit measured: {len(tasks())} claims and the fast-mode check", flush=True)


if __name__ == "__main__":
    main()
