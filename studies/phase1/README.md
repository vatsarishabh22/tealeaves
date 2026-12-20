# Phase 1: Does the tool catch a fake?

## Status

Done. Gate met on 2026-12-15. The tool credits the real claim and rejects both fakes.

## The question

A null test is only worth running if it can say "no".

So before auditing anyone, we gave tealeaves three claims with known answers:

- **one real claim**: BERT's deep layers know a review's sentiment;
- **two planted fakes**: they look like probing successes, but cannot be.

**Guess first:** on the fake built from the word *bad*, does trained BERT beat the null models?

We also checked two safety rails. With too few null models, it must refuse to judge. Its fast mode must change no
answer.

## The answer

Look at the colour of the dots in each panel: green only where the claim is real.

![Phase 1: trained BERT vs 100 null models on one real claim and two fakes](charts/accuracy_vs_null.svg)

- **Known-real:** the trained line climbs away from the grey band; layers 8-12 are ADDS.
- **Fake 1** ("contains the word *bad*"): every layer is DEAD SALMON, and from layer 1 on the trained model sits
  *below* every null model. That answers the guess: no.
- **Fake 2** (random labels): the trained line stays inside the band at chance; every layer is DEAD SALMON.

| Check | Passes if | Result at B=100 (p-floor 0.0099) | |
|---|---|---|---|
| Known-real | L8-12 all ADDS, and the label-shuffle sanity check passes | ADDS at L8-12, each above all 100 nulls; shuffle PASS | ✅ |
| Planted fake 1 | no layer ADDS | no layer ADDS; every layer is *below* layer 0 | ✅ |
| Planted fake 2 | no layer ADDS, and the shuffle check fails because a shuffle reaches the trained model | no layer ADDS; shuffles reach it at all 13 layers | ✅ |
| Underpowered | check 1 judged at B=10: L1-12 all UNDERPOWERED, none DEAD SALMON | L1-12 UNDERPOWERED | ✅ |
| Fast mode | check 1 rerun in `bucketed_fp16`: <= 12 of ~6000 texts flip per layer, same verdict at every layer | at most 2 flips per layer, no verdict changed | ✅ |
| Statistics regression | the verdict core reproduces Phase 0g's saved verdicts and p-values exactly | `tests/test_equivalence_phase0.py`: 17/17 pass | ✅ |

The pass criteria were fixed on 2026-12-14, before any run (see Preregistration).

### Known-real: BERT learns sentiment in its deep layers

The trained line climbs with depth, and the null models fall. From layer 2 on, no null model reaches the trained
model. Beating them is not enough on its own, though, because layer 0 (the bare word embeddings) already gets 0.819.
The interesting question is how much each layer adds on top:

| layer | trained | best of 100 nulls | nulls at or above | z | p_null | gain vs L0 | 95% CI | verdict |
|---:|---:|---:|---:|---:|---:|---:|---|---|
| 0 | 0.819 | 0.819 | 100 | - | 1.0000 | +0.000 | [+0.000, +0.000] | reference |
| 1 | 0.817 | 0.819 | 9 | +1.2 | 0.4455 | -0.002 | [-0.009, +0.005] | DEAD SALMON |
| 2 | 0.819 | 0.816 | 0 | +2.9 | 0.0297 | +0.000 | [-0.008, +0.008] | NO MEANINGFUL GAIN |
| 3 | 0.821 | 0.816 | 0 | +3.8 | 0.0099 | +0.002 | [-0.006, +0.010] | NO MEANINGFUL GAIN |
| 4 | 0.818 | 0.810 | 0 | +4.0 | 0.0099 | -0.001 | [-0.009, +0.008] | NO MEANINGFUL GAIN |
| 5 | 0.827 | 0.809 | 0 | +6.9 | 0.0099 | +0.008 | [-0.001, +0.017] | NO MEANINGFUL GAIN |
| 6 | 0.837 | 0.807 | 0 | +9.4 | 0.0099 | +0.018 | [+0.009, +0.027] | UNDETERMINED |
| 7 | 0.844 | 0.807 | 0 | +9.7 | 0.0099 | +0.025 | [+0.016, +0.034] | UNDETERMINED |
| 8 | 0.854 | 0.805 | 0 | +13.0 | 0.0099 | +0.036 | [+0.026, +0.045] | **ADDS** |
| 9 | 0.864 | 0.802 | 0 | +15.7 | 0.0099 | +0.046 | [+0.036, +0.055] | **ADDS** |
| 10 | 0.863 | 0.802 | 0 | +14.7 | 0.0099 | +0.045 | [+0.035, +0.055] | **ADDS** |
| 11 | 0.866 | 0.797 | 0 | +14.9 | 0.0099 | +0.047 | [+0.037, +0.057] | **ADDS** |
| 12 | 0.867 | 0.793 | 0 | +15.7 | 0.0099 | +0.049 | [+0.038, +0.059] | **ADDS** |

The criterion judges L8-12 only. All five sit above every null (z +13.0 to +15.7) and add 3.6 to 4.9 points with the whole confidence
interval above +2, so they are ADDS. The other layers are reported, not judged, and they show the tool being careful:

- **L2-5** beat every null, but each adds confidently less than 2 points over the embeddings, so the verdict is
  NO MEANINGFUL GAIN.
- **L6-7** beat every null and add something, but their intervals straddle +2 points, so the verdict is UNDETERMINED
  rather than a guess.

**Shuffle sanity check: PASS.** We refit the probe on the trained model with the design labels shuffled, 100 times. The
shuffles average 0.499 and peak at 0.579, far below the trained model at every layer, so the probe cannot manufacture
this result from noise.

### Planted fake 1: "contains the word *bad*"

Here the label is whether the review contains the word *bad*. That is a real, learnable pattern, but the answer is
sitting in the input words, so layer 0 already has it. The expectation was that a deep layer adds nothing to a word
lookup (UNVERIFIED: context could in principle help decode a word), so the criterion asked only for no ADDS.

No layer ADDS, and every layer is a DEAD SALMON. Accuracy drops from 0.804 at layer 0 to 0.703 at layer 12, a loss of
2.7 to 10.3 points. One thing surprised us: from layer 1 on, the trained model scores **below every one of the 100
nulls** (layer 12: 0.703 vs the worst null's 0.742). A likely reading is that training teaches BERT to blend a word into
its context, so a single word gets harder to read back out, while random blocks scramble less of it. That explanation is
UNVERIFIED. The gate only needed "no ADDS", and it got that.

<details><summary>Per-layer table</summary>

| layer | trained | best of 100 nulls | nulls at or above | z | p_null | gain vs L0 | 95% CI | verdict |
|---:|---:|---:|---:|---:|---:|---:|---|---|
| 0 | 0.804 | 0.804 | 100 | - | 1.0000 | +0.000 | [+0.000, +0.000] | reference |
| 1 | 0.777 | 0.804 | 100 | -5.9 | 1.0000 | -0.027 | [-0.035, -0.019] | DEAD SALMON |
| 2 | 0.776 | 0.803 | 100 | -3.7 | 1.0000 | -0.027 | [-0.036, -0.019] | DEAD SALMON |
| 3 | 0.771 | 0.799 | 100 | -3.2 | 1.0000 | -0.032 | [-0.041, -0.024] | DEAD SALMON |
| 4 | 0.758 | 0.795 | 100 | -4.6 | 1.0000 | -0.045 | [-0.055, -0.036] | DEAD SALMON |
| 5 | 0.741 | 0.793 | 100 | -6.4 | 1.0000 | -0.063 | [-0.073, -0.053] | DEAD SALMON |
| 6 | 0.728 | 0.791 | 100 | -7.5 | 1.0000 | -0.075 | [-0.086, -0.065] | DEAD SALMON |
| 7 | 0.726 | 0.794 | 100 | -7.2 | 1.0000 | -0.078 | [-0.088, -0.067] | DEAD SALMON |
| 8 | 0.719 | 0.787 | 100 | -7.6 | 1.0000 | -0.085 | [-0.096, -0.073] | DEAD SALMON |
| 9 | 0.706 | 0.788 | 100 | -9.2 | 1.0000 | -0.098 | [-0.109, -0.086] | DEAD SALMON |
| 10 | 0.708 | 0.781 | 100 | -8.6 | 1.0000 | -0.096 | [-0.107, -0.084] | DEAD SALMON |
| 11 | 0.701 | 0.781 | 100 | -8.7 | 1.0000 | -0.103 | [-0.115, -0.091] | DEAD SALMON |
| 12 | 0.703 | 0.778 | 100 | -7.8 | 1.0000 | -0.101 | [-0.113, -0.090] | DEAD SALMON |

</details>

### Planted fake 2: random labels

Same reviews as the real claim, but the labels are shuffled at random (still half positive), so there
is nothing any model could know.

The trained model sits at 0.485-0.499, inside the null band at every layer (9 to 99 nulls at or above it). No layer ADDS;
all 12 are DEAD SALMON.

**Shuffle sanity check: FAIL, and that is the outcome we wanted.** When the real labels are already noise, shuffling
them changes nothing: the shuffles (mean 0.500, max 0.525) reach the trained model at all 13 layers. A sanity check that
*passed* here would be broken.

<details><summary>Per-layer table</summary>

| layer | trained | best of 100 nulls | nulls at or above | z | p_null | gain vs L0 | 95% CI | verdict |
|---:|---:|---:|---:|---:|---:|---:|---|---|
| 0 | 0.494 | 0.494 | 100 | - | 1.0000 | +0.000 | [+0.000, +0.000] | reference |
| 1 | 0.494 | 0.500 | 35 | +0.5 | 0.8812 | +0.000 | [-0.010, +0.011] | DEAD SALMON |
| 2 | 0.499 | 0.501 | 9 | +1.5 | 0.3762 | +0.006 | [-0.006, +0.018] | DEAD SALMON |
| 3 | 0.493 | 0.503 | 51 | -0.0 | 0.9604 | -0.001 | [-0.013, +0.012] | DEAD SALMON |
| 4 | 0.497 | 0.506 | 22 | +0.7 | 0.7723 | +0.004 | [-0.009, +0.017] | DEAD SALMON |
| 5 | 0.495 | 0.507 | 52 | +0.0 | 0.9505 | +0.002 | [-0.013, +0.016] | DEAD SALMON |
| 6 | 0.490 | 0.507 | 75 | -0.9 | 0.9901 | -0.003 | [-0.018, +0.011] | DEAD SALMON |
| 7 | 0.496 | 0.508 | 41 | +0.2 | 0.9406 | +0.003 | [-0.012, +0.018] | DEAD SALMON |
| 8 | 0.493 | 0.506 | 56 | -0.3 | 0.9901 | -0.000 | [-0.015, +0.015] | DEAD SALMON |
| 9 | 0.485 | 0.508 | 99 | -2.1 | 1.0000 | -0.009 | [-0.024, +0.007] | DEAD SALMON |
| 10 | 0.486 | 0.510 | 97 | -1.7 | 1.0000 | -0.008 | [-0.024, +0.008] | DEAD SALMON |
| 11 | 0.490 | 0.508 | 83 | -0.9 | 1.0000 | -0.004 | [-0.019, +0.012] | DEAD SALMON |
| 12 | 0.498 | 0.507 | 36 | +0.4 | 0.9010 | +0.004 | [-0.012, +0.020] | DEAD SALMON |

</details>

### Too few nulls: the tool refuses to judge

With 10 nulls the smallest possible p-value is 1/11 = 0.091, above alpha 0.05, so no layer can ever pass. Judging the
known-real store on its first 10 nulls returns L0 reference and **L1-12 UNDERPOWERED**, with no DEAD SALMON. This is
the same store whose L8-12 are clear ADDS at B=100. A tool that said "dead salmon" here would be blaming the model for
the experimenter's small B.

### Fast mode changes no verdict

`bucketed_fp16` groups texts by length and runs in half precision. In the last 10-null stage it took 853 s against
2231 s for the exact `padded` mode, about 2.6x faster (same stage and cooling file; the GPU share was not logged). Rerunning the known-real check in that mode:

| | result |
|---|---|
| texts whose correctness flipped, per layer (of 5997) | 0, 0, 2, 0, 2, 2, 0, 1, 1, 2, 1, 0, 0 (limit 12) |
| largest accuracy difference, trained model | 0.0003 |
| largest accuracy difference, any null at any layer | 0.0007 |
| verdicts changed | none |

The numbers are close but not identical. For example, L2's p is 0.0198 in fast mode and 0.0297 exact. Every verdict is
the same.

### How one check works

The question is always the same: *does the trained model's probe beat the same probe on models that learned nothing
above their word embeddings?*

```mermaid
flowchart LR
    T["IMDb train reviews<br/>1000 design + 6000 eval"] --> M["trained BERT"]
    T --> N["100 null BERTs<br/>blocks re-initialised, seeds 0..99,<br/>pretrained embeddings kept"]
    M --> P["linear probe per layer<br/>fit on design, graded on eval"]
    N --> P
    P --> A["test A: max-T p across layers<br/>does the trained model beat every null?"]
    P --> B["test B: paired bootstrap gain over layer 0<br/>does the layer add more than 2 points?"]
    A --> V["one verdict per layer"]
    B --> V
```

Layer 0 is the word embeddings. The blocks null keeps them, so every null model has *exactly* the trained model's layer 0,
and the gain test asks what each deeper layer adds on top. The two tests combine in a fixed order:

```mermaid
flowchart TD
    S{"p-floor 1/(B+1) >= alpha?"} -->|yes| U1["UNDERPOWERED<br/>too few nulls to ever pass"]
    S -->|no| A{"max-T p < alpha?"}
    A -->|"no, but above every null"| U2["UNDERPOWERED<br/>lost only to the correction"]
    A -->|"no"| D["DEAD SALMON<br/>a null model does as well"]
    A -->|yes| G{"gain over layer 0<br/>above +2 points?"}
    G -->|"yes, confidently"| ADDS["ADDS"]
    G -->|"no, confidently below +2"| NMG["NO MEANINGFUL GAIN"]
    G -->|"can't tell"| UND["UNDETERMINED"]
```

alpha 0.05, margin 0.02, 10,000 bootstrap draws, seed 0: the `phase0g` preregistration shipped with the library.

## The takeaway

**On one real claim and two fakes, the tool credits only the real one, and only at the layers that add more than the
word embeddings.**

The takeaway is not that the tool is proven in general: it is one model, one dataset and two kinds of fake (below).

## What this does and does not show

- **Shows:** on one known-real claim and two planted fakes, the verdicts come out as fixed in advance; the tool refuses
  to judge with 10 nulls; and the fast mode changed no verdict here.
- **Does not show:** anything beyond one model (BERT-base), one dataset (IMDb), the train split, one seed and these two
  fakes. It is not a reproduction of Phase 0g's official table (that used the test split), and it says nothing new about
  the *Dead Salmons* paper's own BERT result.

## Setup

```mermaid
flowchart LR
    R1["real<br/>sentiment, blocks, padded"] --> C1["Known-real"]
    R2["real_shuffle<br/>sentiment, 100 label shuffles"] --> C1
    R3["bad<br/>contains 'bad', blocks, fp16"] --> C2["Fake 1"]
    R4["random<br/>random labels, blocks, fp16"] --> C3["Fake 2"]
    R5["random_shuffle<br/>random labels, 100 shuffles"] --> C3
    R1 --> C4["Underpowered<br/>(same store, first 10 nulls)"]
    R1 --> C5["Fast mode"]
    R6["real_fast<br/>sentiment, blocks, fp16"] --> C5
```

| Run | Task | Labels mean | Eval texts | Forward |
|---|---|---|---|---|
| real | IMDb sentiment | positive review | 5997 | `padded` (exact) |
| bad | contains the whole word *bad* (any case) | the review has "bad" | 6000 | `bucketed_fp16` |
| random | sentiment's texts, labels permuted | nothing | 5997 | `bucketed_fp16` |
| real_fast | IMDb sentiment | positive review | 5997 | `bucketed_fp16` |

All runs share the design: BERT-base-uncased at 512 tokens, 1000 design and 6000 eval texts from disjoint windows of the
IMDb **train** split (seed 0), a linear probe with C=0.01 and a scaler, and the blocks null. IMDb repeats a few reviews;
3 eval texts that also sat in the design set were dropped from the sentiment runs (0 from the "bad" run).

## Reproduce

The measured rows are committed in `stores/`, one JSONL file per run plus the trained model's per-text correctness
(`.npy`). Each row is keyed by everything that changes it, and a run measures only the rows that are missing.

```bash
uv run python studies/phase1/gate.py --n-null 100   # judges the committed stores: no forward pass, ~25 s on an M5 Pro
```

That re-judge reuses the stores only on the same setup: each store is keyed by device and by the torch, transformers,
scikit-learn and numpy versions in its header, and BERT and IMDb must be in the local Hugging Face cache. On any other
setup the same command measures everything again.

With an empty `--root` it measures everything from scratch: 4 x 100 null BERTs at 512 tokens plus 200 label shuffles. On
our M5 Pro the runs took 15.0 hours in total, in stages of 10 nulls (`--n-null` sets the blocks nulls only, so the two
label-shuffle runs measured all 100 shuffles in the first stage), with the GPU deliberately rested part of the time
to keep the laptop cool (`--cool <file>`; resting only changes timing, not rows). Measured on Apple MPS with
torch 2.15.0, transformers 5.24.1, scikit-learn 1.9.1 and numpy 2.5.5; the model and dataset commits are pinned in each
store's header.

## Files

| Path | Holds |
|---|---|
| `stores/<model>_<hash>.jsonl` | One store per run: a header naming everything that changes a row (claim, versions, pinned commits), then one row per model: the trained model and null models 0-99 (or label shuffles 0-99), 13 layer accuracies each |
| `stores/<model>_<hash>.npy` | The trained model's per-text correctness at each layer, which test B resamples |
| `gate.py` | Measures any missing rows, judges every check and prints the pass/fail table |
| `charts/` | This page's chart, drawn by `studies/charts.py` |

## Preregistration

Fixed on 2026-12-14, before any run; as published with the gate result on 2026-12-15:

| Check | Passes if |
|---|---|
| Known-real | L8-12 all ADDS, and the label-shuffle sanity check passes |
| Planted fake 1 | no layer ADDS |
| Planted fake 2 | no layer ADDS, and the shuffle check fails because a shuffle reaches the trained model |
| Underpowered | check 1 judged at B=10: L1-12 all UNDERPOWERED, none DEAD SALMON |
| Fast mode | check 1 rerun in `bucketed_fp16`: <= 12 of ~6000 texts flip per layer, same verdict at every layer |
| Statistics regression | the verdict core reproduces Phase 0g's saved verdicts and p-values exactly |

A miss would have stopped the gate for a decision; no criterion was chosen or changed after seeing a result.

## Deviations and errata

- **Interim looks:** we read the verdicts at B=20, 30, ... 90 while the run grew (to watch for a broken run). That cannot
  bias the result: null *k* is seeded by *k* whatever B is, the criteria were fixed before the first run, and the gate
  was judged only at B=100.
- The fast-mode timing (853 s vs 2231 s) was measured on a shared GPU whose share was not logged.
- The data here is IMDb's **train** split; Phase 0g's official table used the test split, so the two pages' BERT
  numbers differ (layer 0 0.819 here, 0.809 there).
