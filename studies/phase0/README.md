# Phase 0: Do sentiment probes beat 100 null models?

## Status

Done. Deep layers beat 100 null models in all four models. So do some early layers that add almost nothing.

## The question

A probe reads sentiment from BERT's layer 8 at 85%.

Did training put it there? Not necessarily.

The words alone carry sentiment. A model that learned nothing above them might score the same.

**Guess first:** of BERT's 12 layers, how many beat 100 such null models? How many add 2 points over the words?

[Méloux et al. (2025)](https://www.alphaxiv.org/abs/2512.18792) proposed this test. They report that no BERT layer
passes. We rebuilt their IMDb setup and matched their layer 0. Every rule was fixed before the test data was read.

## The answer

Look at where the dots leave the grey band, and at their colour.

![Probe accuracy per layer: trained model vs 100 null models, four models](charts/accuracy_vs_null.svg)

- **The answer to the guess:** 10 of BERT's 12 layers beat every null model (layers 3-12). Only 5 add 2 points over
  the words (layers 8-12).
- Each dot is the trained model's accuracy on 5,998 held-out reviews. The grey band spans its 100 null models.
- Deep layers sit far above every null model in all four models (green).
- Early layers also clear the band, yet many of them are amber: they beat the null models but add little over layer 0.

| Model | Layer 0 | Best layer | DEAD SALMON | NO MEANINGFUL GAIN | UNDETERMINED | ADDS |
|---|---|---|---|---|---|---|
| BERT | 0.809 | 0.868 (L10) | 1-2 | 3-5 | 6-7 | 8-12 |
| RoBERTa | 0.813 | 0.909 (L8) | – | 1 | 2 | 3-12 |
| GPT-2 | 0.825 | 0.882 (L8) | – | 1-3 | 4-5 | 6-12 |
| Pythia-160M | 0.806 | 0.865 (L7) | – | 1-2 | 3 | 4-12 |

Verdicts are defined once, in [the studies index](../README.md#words-used-on-every-page). No layer is UNDERPOWERED.

### What each layer adds over layer 0

The second test asks how much each layer adds on top of the word embeddings. Look at which side of the dashed line
each interval falls.

![BERT: gain over layer 0 per layer, with 95% intervals and the 2-point margin](charts/bert_gain_over_layer0.svg)

- BERT's layers 3-5 beat the null models, but their gain over layer 0 is -0.2 to +0.8 points, confidently under 2.
- Layers 6-7 add something, but their intervals reach both sides of the line: undetermined.
- From layer 8 on, the whole interval sits above the line: ADDS.

## The takeaway

**Beating null models is not enough: in every model, one to three early layers pass the null test while adding less
than 2 points over the word embeddings.**

The takeaway is not that probing is broken. Deep layers do encode sentiment beyond the words, by a wide margin. A
claim about a layer needs both tests.

## What this does and does not show

- **Shows:** on IMDb sentiment, for BERT, RoBERTa, GPT-2 and Pythia-160M, which layers beat 100 null models and which
  add over the word embeddings, with rules fixed before the test reviews were read.
- **Shows:** the paper's "no layer is distinguishable" is **not reproduced**. BERT's layers 3-12 score above every one
  of the 100 null models. Our setup is not identical to theirs, so this is "not reproduced; setup unmatched;
  unresolved", not a refutation.
- **Shows:** shuffling the labels does not catch the early-layer problem. Probes on shuffled labels stay near chance
  (at most 0.575), so that check passes in all four models; it asks whether the labels matter, not whether training
  put sentiment there.
- **Does not show:** anything about other tasks, other probes (only a linear probe on mean-pooled states) or other
  null models (only blocks re-initialised, embeddings kept).
- **Does not show:** why the paper reports "not significant" everywhere. UNVERIFIED; no explanation found.
- Phases 0b, 0c, 0e and 0f are exploratory: their choices were made after seeing data. Phases 0d and 0g were frozen
  in advance. See the lab record.

## Setup

| | |
|---|---|
| Data | IMDb. Probes fit on 1,000 training reviews (500 per class, seed 0); graded on 5,998 test reviews never used before (positions 5,000-7,999 per class; 2 exact duplicates of training reviews dropped) |
| Models | `bert-base-uncased`, `roberta-base`, `gpt2`, `EleutherAI/pythia-160m` |
| Probe | Mean over the review's tokens at each layer (up to 512 tokens), standardised, logistic regression with C = 0.01 |
| [Null models](../README.md#words-used-on-every-page) | 100 per model, seeds 0-99; 100 label shuffles as a sanity check |
| Statistics | Test A and test B as in [the studies index](../README.md#words-used-on-every-page): alpha 0.05, margin 0.02, max-T across layers |

## Reproduce

```bash
# Judge the committed results (seconds): the verdict table for one model
uv run python studies/phase0/run.py --holdout --report-only --model bert-base-uncased --split test --offset 5000 --n-texts 6000 --max-len 512 --C 0.01

# Redraw this page's charts (and every other study's) from the committed results
uv run python studies/charts.py

# Measure again from scratch, per model (the official 4-model run took 30 Nov to 2 Dec on an Apple M5 Pro).
# The script resumes into results/holdout/: move those files aside first, or it finds every row done.
uv run python studies/phase0/run.py --holdout --model bert-base-uncased --split test --offset 5000 --n-texts 6000 --max-len 512 --C 0.01 --n-null 100
```

The root README's Quickstart judges the same files with `tealeaves.judge` in a few lines of Python.

## Files

| Path | Holds |
|---|---|
| `results/holdout/phase0g_holdout_<model>_review_test_o5000_n6000_len512_scale_C0.01_s0.jsonl` | One row per model run: the trained model, 100 null models, 100 label shuffles, and checkpoints (BERT, Pythia), each with 13 layer accuracies |
| `results/holdout/...s0.npz` | The trained model's per-review correctness at each layer, which test B resamples |
| `results/holdout/phase0g_official_report.txt` | The official verdict report, read once on 2026-12-02 |
| `results/<null>/`, `results/gain/` | The earlier, exploratory runs (Phases 0 to 0f) |
| `run.py` | The frozen Phase 0 script |
| `charts/` | This page's charts, drawn by `studies/charts.py` |

## Preregistration

Frozen on 2026-11-30, before any test review was read; quoted verbatim from the lab record below.

### Phase 0g OFFICIAL RUN — FROZEN 2026-11-30 (N=6000, throttle 75%)
- Eval: IMDb **test** positions 5000-7999 per class (`--split test --offset 5000 --n-texts 6000`); positions >= 8000/class untouched.
- Design: 1000 IMDb train reviews (positions 0-499/class, seed 0), one probe per layer, C=0.01, scaler, review unit, 512 tokens.
- Nulls: B=100 random-layer models (random_000..099, embeddings kept), max-T, floor 1/101; 100 label shuffles; checkpoints for BERT and Pythia.
- Rules: verdict_g as coded (UNDERPOWERED / DEAD SALMON p_A>=0.05 / ADDS BH p_above<0.05 / NO MEANINGFUL GAIN BH p_below<0.05 / UNDETERMINED), delta=0.02.
- Primary hypothesis: at least one layer that passes A AND is NO MEANINGFUL GAIN, in >= 2 of 4 models (rehearsal candidates: BERT L6, GPT-2 L3, Pythia L1-3).
- Batching: 10 rounds; round r runs `--n-null 10r` for all 4 models (round 1 also does shuffles + ckpts). Seeds = index, so no model repeats.
  No interim verdict tables (`--no-report`), no stopping early; the report is read once, after round 10.
- Amendment before any data (2026-11-30 20:05): 2 eval reviews are exact copies of design reviews (IMDb cross-split duplicates, both negative); they are dropped, so eval n = 5998. The file name keeps n6000.


## Deviations and errata

- 2026-11-30, before any data: 2 eval reviews were exact copies of design reviews and were dropped (eval n = 5,998;
  file names keep n6000). In the preregistration above.
- During the run: RoBERTa's trained accuracy was quoted once by mistake; round 3 ran slowly while the machine slept;
  speed benchmarks shared the GPU in round 8. No rule or N changed after any of them.
- 2026-12-02: bug fixes after the freeze left the official report byte-identical (lab record, "Post-freeze bug fixes").
- 2026-12-15: the library reads four rehearsal cells (B = 20, not evidence) as UNDERPOWERED rather than DEAD SALMON.
  No official cell changes.
- Errata to the lab record: the run 5 and run 6 result files were later renamed to include the model and split
  (`phase0_blocks_bert-base-uncased_review_train_...`, `phase0_shuffle_bert-base-uncased_review_train_...`); the
  `logs/` files it cites are not published.

## Lab record

Everything below is the study as it happened, in order: every preregistration verbatim, every run, every deviation.
It is kept unedited so the rules can be checked against the dates they were frozen.

### Phase 0: reproduce Dead Salmons IMDb probe (arXiv 2512.18792, App. A.1, Fig. 4A)

Paper claim: probes on pretrained BERT-base are "not statistically distinguishable"
from probes on 100 random re-initialisations at ANY layer (Fig. 4A marks every layer "ns").

Setup: 1000 balanced IMDb train reviews (seed 0), mask-aware mean pooling per layer,
StandardScaler + LogisticRegression(C=1), same 10 stratified folds for every model,
Monte-Carlo p with +1 correction (paper Eq. 2), Benjamini-Hochberg across 13 layers.
Null "blocks" = transformer blocks random, pretrained embeddings kept (Fig. 4A shows
layer 0 identical for both, so the paper used this). Null "full" = every weight random.

"Indistinguishable" below means raw MC p > 0.05; BH-adjusted values are in the report output.

| Run | Null | Tokens | Nulls | Pretrained acc (L0 -> best) | Result |
|---|---|---|---|---|---|
| 1 | full | 128 | 100 | 0.688 -> 0.769 | all 13 layers above every null (z 2.5-9.0) |
| 2 | blocks | 128 | 100 | 0.688 -> 0.769 | layers 0,1,2,5 indistinguishable; 3-4 and 6-12 above every null (z 2.5-6.9) |
| 3 | blocks | 512 | 30 | 0.767 -> 0.851 | layers 0-3 indistinguishable; 4-12 above all 30 nulls (z 3.6-8.7) |
| 4 | full | 512 | 30 | 0.767 -> 0.851 | all 13 layers above all 30 nulls (z 3.3-11.1) |

What reproduces: the SHAPE of Fig. 4A. Layer 0 identical under the blocks null,
pretrained rises with depth, null falls with depth, gap grows with depth.

What does not: the "ns" labels. With Eq. 2, later layers that sit above every null get
the smallest possible p. Their own figure shows the pretrained line above all plotted
null lines from layer ~4 (gap ~0.15 at layer 12 vs. ours 0.09 in run 3, blocks null, 512 tokens), so a closer setup
should widen the gap, not close it. The arXiv TeX source contains no code and no test
other than Eq. 2. Why they report "ns" is UNVERIFIED (no explanation found).

Caveats (runs 1-4; first and last bullets SUPERSEDED by the tighten step below):
- Our layer 0 is 0.767 vs. their ~0.825 (eyeballed from Fig. 4A), so text/probe setup still
  differs (layer 0 depends only on texts + probe). Prime suspect: the paper says "1000
  sentences" (Fig. 1: "300 IMDb sentences"); we probed whole reviews truncated to 128/512
  tokens. Next: sweep text unit first, then scaler / C, on the pretrained model until
  layer 0 is ~0.825, then rerun the blocks null once.
- Wording until then: "not reproduced; setup unmatched; unresolved" (not "refuted").
- Run 3 BH verdict is knife-edge: exactly 9 layers at the B=30 floor give p_BH = 0.0466;
  with 8 every layer would read "dead salmon". Report "above all nulls + z", not counts.
  Verdict design must handle the p-floor in Phase 1.
- Not yet varied (runs 1-4): text sampling, probe C, data seed.

### Tighten step: PRE-REGISTERED 2026-11-28 (before any cell ran)

Gate (redefined 2026-11-28): our setup matches the paper's layer-0 accuracy
(within ±0.02 of ~0.825, eyeballed from Fig. 4A), then report what the blocks null shows.
Reproducing the paper's "ns" labels is NOT required.

Grid: pretrained model only, seed 0, n=1000, every cell run and reported (36 cells).
| knob | values |
|---|---|
| text | sentence (len 128) · review len 128 · review len 512 |
| scaler | on · off |
| C | 1e-4 · 1e-3 · 1e-2 · 1e-1 · 1 · 10 |
Sentence rule (fixed): `<br />` -> space; split after `. ! ?` + whitespace; drop sentences
< 5 words; pick one per review with `random.Random(seed)`; label = the review's label.
The two review/scaler/C=1 cells already exist (pretrained rows of runs 1-4) and are reused.

Selection (layer-0 pretrained accuracy only; the blocks null shares layer 0 exactly):
1. Eligible: layer 0 in [0.805, 0.845].
2. Ties by paper fidelity, not closeness: sentence > review 512 > review 128; then scaler on > off;
   then C nearest 1 on a log scale.
3. Chosen cell rerun at seeds 1 and 2: reported, not used to reselect.
4. Blocks null, B=100, on the chosen cell (seed 0); report every layer with z, p, p_BH,
   "above all nulls", p-floor 0.0099.
Stopping rule: no eligible cell -> stop, report all 36 cells. No ad hoc grid extension.
Known risk: layer-0 SE ~0.012 at n=1000, so the band is < 2 SE; with 36 cells a chance hit is likely.

#### Grid results
Layer-0 / layer-12 pretrained accuracy, seed 0, n=1000 (raw: `logs/phase0_tighten_grid.log`;
review/scale/C=1 cells are runs 1-4's pretrained rows). **Bold** = in band [0.805, 0.845].
| text | scaler | C=1e-4 | 1e-3 | 1e-2 | 0.1 | 1 | 10 |
|---|---|---|---|---|---|---|---|
| sentence | on  | .618/.695 | .638/.710 | .640/.697 | .619/.673 | .606/.658 | .605/.645 |
| sentence | off | .577/.672 | .596/.677 | .625/.698 | .640/.697 | .648/.681 | .613/.662 |
| review 128 | on  | .687/.779 | .731/.803 | .724/.798 | .703/.777 | .688/.760 | .680/.759 |
| review 128 | off | .640/.749 | .657/.752 | .665/.783 | .713/.802 | .736/.792 | .714/.775 |
| review 512 | on  | .749/.815 | .792/.850 | **.811/.866** | .794/.849 | .767/.838 | .756/.838 |
| review 512 | off | .640/.783 | .684/.785 | .707/.806 | .775/.849 | **.810/.863** | **.806/.850** |

Readings:
- Sentence unit LOWERS layer 0 (0.58-0.65) - the prime suspect is rejected for our sentence rule.
- C matters more than expected: review 512 + scaler goes 0.767 (C=1) -> 0.811 (C=0.01).
- Selected by the pre-registered rule: **review 512, scaler on, C=0.01** (L0 0.811, L12 0.866;
  paper ~0.825 / ~0.89). Three in-band cells, all review 512; chance hit is possible (band < 2 SE).

#### Seed recheck of the chosen cell (reported, not used to reselect)
| seed | L0 | L12 |
|---|---|---|
| 0 | 0.811 | 0.866 |
| 1 | 0.807 | 0.863 |
| 2 | 0.834 | 0.849 |
All three in band.

#### Run 5: blocks null, B=100, review 512 / scaler / C=0.01, seed 0 (p-floor 0.0099, BH over 13 layers)
Raw: `results/blocks/phase0_blocks_review_n1000_len512_scale_C0.01_s0.jsonl`, log `logs/phase0_tighten_blocks.log`.
| layer | pretrained | null mean | null max | nulls >= pretrained | z | p | p_BH | verdict |
|---|---|---|---|---|---|---|---|---|
| 0 | 0.811 | 0.811 | 0.811 | 100 (identical) | - | 1.000 | 1.000 | not distinguishable |
| 1 | 0.806 | 0.803 | 0.818 | 31 | 0.5 | 0.317 | 0.374 | not distinguishable |
| 2 | 0.800 | 0.801 | 0.818 | 58 | -0.1 | 0.584 | 0.633 | not distinguishable |
| 3 | 0.815 | 0.797 | 0.816 | 1 | 2.1 | 0.020 | 0.026 | beats null |
| 4 | 0.821 | 0.795 | 0.811 | 0 | 3.2 | 0.0099 | 0.014 | beats null |
| 5 | 0.849 | 0.791 | 0.807 | 0 | 6.6 | 0.0099 | 0.014 | beats null |
| 6 | 0.841 | 0.789 | 0.806 | 0 | 6.0 | 0.0099 | 0.014 | beats null |
| 7 | 0.841 | 0.787 | 0.804 | 0 | 5.9 | 0.0099 | 0.014 | beats null |
| 8 | 0.845 | 0.784 | 0.806 | 0 | 5.9 | 0.0099 | 0.014 | beats null |
| 9 | 0.851 | 0.782 | 0.805 | 0 | 6.8 | 0.0099 | 0.014 | beats null |
| 10 | 0.867 | 0.779 | 0.807 | 0 | 8.6 | 0.0099 | 0.014 | beats null |
| 11 | 0.867 | 0.778 | 0.807 | 0 | 7.9 | 0.0099 | 0.014 | beats null |
| 12 | 0.866 | 0.777 | 0.803 | 0 | 8.6 | 0.0099 | 0.014 | beats null |

**Gate (redefined 2026-11-28): MET.** Layer 0 = 0.811, inside 0.825 ± 0.02 (seeds 1-2: 0.807, 0.834).
What the blocks null shows with the matched layer 0: layers 4-12 sit above all 100 nulls (z 3.2-8.6),
layer 3 above 99 of 100, layers 1-2 indistinguishable, layer 0 identical by construction.
Same picture as runs 2-3, now with layer 0 matched and B=100. The paper's "no layer is
distinguishable" is still not reproduced; its cause is UNVERIFIED. Remaining unmatched: our
L12 gap 0.089 vs the paper's ~0.15 (eyeballed); our null L12 0.777 vs their ~0.72-0.77.
Wording: "not reproduced with layer 0 matched; cause unresolved" (never "refuted").

Caveats on run 5 (read before citing it):
- We matched the paper's layer-0 NUMBER, not its stated setup: the paper says "sentences"; our match
  uses whole reviews (512 tokens) and C=0.01. Three cells hit the band, so layer 0 alone does not
  identify the paper's probe.
- Only one sentence rule was tested (one random >=5-word sentence per review). "Sentences lower
  layer 0" holds for that rule only; other sentence definitions are UNVERIFIED.
- Layer 12: ours 0.866 vs. paper ~0.89 (outside ±0.02; not part of the gate).
- The grid log filtered out sklearn ConvergenceWarnings, so convergence of the no-scaler / high-C
  cells is unknown. The chosen cell (scaler, C=0.01) converges easily, so the selection is unaffected.
- The thread cap (OMP etc. = 2) was applied after 8 of 101 models; layer 0 is identical across all 100
  nulls (sd 0.000), consistent with capped and uncapped runs agreeing.

### Phase 0b: null x model matrix: PRE-REGISTERED 2026-11-29 (before any cell ran)
Fixed probe for every model, no per-model tuning: review 512 tokens, scaler on, C=0.01, seed 0,
same 1000 texts, same 10 folds (built on the true labels). Every cell run and reported.
| model | blocks null (B=100) | label shuffle (B=100) | early checkpoints (curve, no p) |
|---|---|---|---|
| bert-base-uncased | done (run 5) | yes | MultiBERTs seed 0: 0k 20k 40k 100k 200k 500k 1000k 2000k |
| gpt2 | yes | yes | none public |
| EleutherAI/pythia-160m | yes | yes | step 0 512 1000 4000 16000 64000 + main (143000) |
| roberta-base | yes | yes | none public |
Rules fixed in advance:
- Blocks null = keep every embedding weight (BERT/RoBERTa `embeddings.*`, GPT-2 `wte`/`wpe`,
  Pythia `embed_in`), re-init the rest. The script asserts layer-0 features are identical to the
  pretrained model's for every null (abort otherwise).
- Decoders: mask-aware mean pooling; pad with EOS (excluded by the mask). GPT-2's last hidden
  state includes its final LayerNorm (HF convention).
- Label shuffle: the trained model's features, labels permuted with `default_rng(i)`, folds unchanged.
  It tests "can the probe fit noise", not "did the model learn it"; predicted ~0.50 everywhere.
- Checkpoints: one training run, not exchangeable draws, so curves only, no p-values. MultiBERTs is a
  separate run from bert-base-uncased; its 2000k endpoint is reported next to it, not substituted.
- Verdicts as before: MC p (+1), p-floor 0.0099, BH over 13 layers, report "above all nulls" + z.
Order: no-download cells first (BERT shuffle), then downloads (~7.5 GB).

#### Run 6: label shuffle, bert-base-uncased, B=100 (p-floor 0.0099)
Raw: `results/shuffle/phase0_shuffle_bert-base-uncased_review_n1000_len512_scale_C0.01_s0.jsonl`.
Shuffle nulls: mean 0.496-0.502, sd ~0.021, range 0.429-0.566 across all layers. Every layer
(pretrained 0.800-0.867) sits above all 100 shuffles (z 14.1-18.7, p_BH 0.0099). As predicted:
the probe does not fit noise under 10-fold CV. Says nothing about training (layer 0 = embeddings
also passes); compare with run 5, where layers 1-2 fail the blocks null.

#### Phase 0b results (per-layer numbers: `python studies/phase0/run.py --report-only --model <m> --null <n> --max-len 512 --C 0.01`)
Launch incident: overnight 2026-11-29, `uv run` failed at launch for roberta + pythia blocks (likely
internet off; UNVERIFIED); 0 rows written; both rerun 2026-11-30 with identical settings.
| model | blocks null (B=100): layers above null after BH | label shuffle | checkpoints (best layer) |
|---|---|---|---|
| bert-base-uncased | 3-12 (1-2 not distinguishable; 0 identical) | all 13, nulls ~0.50 | MultiBERTs L12: 0.72 (0k) -> 0.88 (2000k) |
| roberta-base | 2-12 (L2 z 2.0, p_BH 0.023; L1 z 1.3 ns; 0 identical) | all 13, nulls ~0.50 | none public |
| gpt2 | 3-12 (1-2 not distinguishable; 0 identical) | all 13, nulls ~0.50 | none public |
| EleutherAI/pythia-160m | 1-12 (L1 z 3.9; 0 identical). NB pretrained L1 0.807 < L0 0.819: L1 "beats" because random blocks degrade the embedding signal fast (null 0.819 -> 0.770), not because L1 adds sentiment | all 13, nulls ~0.50 | L6: 0.62 (step 0) -> 0.87 (step 64000) |

Matrix COMPLETE 2026-11-30 (10/10 cells). Readings:
- Same shape in all 4 models: trained layers beat random layers from the early-middle layers on
  (z up to 8.6 BERT, 10.9 RoBERTa, 13.7 Pythia); label shuffle gives ~0.50 everywhere (probe honest).
- Caveat for interpretation: the blocks null falls with depth in every model (random layers
  degrade the embedding signal). "Beats the blocks null" = "better than random layers", which mixes
  "adds sentiment" with "preserves what the embeddings had". Pythia L1 shows the second case. A
  null that separates the two (e.g. compare against layer 0 of the same model) is UNEXPLORED.

### Phase 0c: "adds" vs "keeps": PRE-REGISTERED 2026-11-30 (before any run)
Problem: the blocks null degrades with depth, so beating it mixes "layer adds sentiment" with
"layer keeps what the embeddings had". (Subtracting layer 0 from both sides is NOT a fix: layer 0 is
identical under the blocks null, so it is the same test.)
Test B (new, within the trained model): per-text correctness from cross_val_predict on the SAME 10
folds; gain_L = acc_L - acc_0; paired bootstrap over the 1000 texts, 10,000 resamples, seed 0;
one-sided p = (1 + #{boot gain <= 0}) / 10001; BH across layers 1-12; report gain + 95% CI.
Test A = the existing blocks-null p_BH (runs 5 and 0b). Fixed probe as 0b. Models: all 4.
Verdict per layer: A pass and B pass -> ADDS; A pass and B fail -> KEEPS; A fail -> DEAD SALMON.
Predictions (written before running): Pythia L1 KEEPS; BERT L3 KEEPS; BERT L5+ ADDS.
Planted checks (asserts): layer 0 vs itself -> p = 1; a layer strictly more often correct -> small p.
Consistency check: mean per-text correctness must equal the stored pretrained accuracy (equal-size folds).
Known limit: the bootstrap resamples texts with the probes fixed, so probe-training variance is not counted.

#### Phase 0c results (raw: `results/gain/phase0c_gain_<model>_...jsonl`, log `logs/phase0c_gain.log`)
Consistency check passed for all 4 models (per-text correctness = stored accuracy).
| model | DEAD SALMON | KEEPS (beats random layers, no gain over L0) | ADDS (both) | largest gain over L0 [95% CI] |
|---|---|---|---|---|
| bert-base-uncased | 1-2 | 3-4 | 5-12 | L10/L11 +0.056 [+0.033, +0.080] |
| roberta-base | 1 | 2-3 | 4-12 | L8 +0.071 [+0.048, +0.095] |
| gpt2 | 1-2 | 3-4 | 5-12 | L9 +0.049 [+0.027, +0.071] |
| EleutherAI/pythia-160m | none | 1-3, 12 | 4-11 | L6 +0.053 [+0.031, +0.075] |
Predictions: all three hit (Pythia L1 KEEPS, BERT L3 KEEPS, BERT L5+ ADDS).
Readings:
- Test A alone over-credits 2 layers per model: BERT/GPT-2 L3-4, RoBERTa L2-3, Pythia L1-3 beat random
  layers without beating their own embeddings. Pythia L12 falls back to KEEPS (gain +0.017, CI spans 0).
- Knife-edge: RoBERTa L4 ADDS at p_B(BH) 0.0464 while its 95% CI [-0.001, +0.039] touches 0
  (one-sided test vs two-sided CI). GPT-2 L12 ADDS at 0.0137. Report gain + CI, not just the label.
- "ADDS" is relative to layer 0 under this probe; probe-training variance not counted (see prereg).

### Status after independent review (2026-11-30): Phase 0b/0c are EXPLORATORY, not findings
Why: every analysis choice after run 5 (KEEPS category, layer-0 reference, bootstrap, max-T) was made on the
same 1000 seed-0 texts, and the 0c "predictions" were written with the accuracies visible. Open threats:
(1) no confirmatory replication on untouched texts / a second dataset; (2) KEEPS = failure to reject, not
shown "no gain" (CI ~±0.02 at n=1000); baselined probing cannot tell "kept" from "swapped" information
(Hewitt et al. 2021); (3) test A depends on one init distribution (HF defaults), whose decay rate sets
where "beats null" starts; (4) z counts init variance only, conditional on this text sample.
Corrections to chat statements (verified from output 2026-11-30): GPT-2 blocks max z is 10.8 (L11), not
8.6. Checkpoints: MultiBERTs L12 0.716 (0k) -> 0.794 (40k, ~half the gain at 2% of training) -> 0.844
(200k, ~80% at 10%) -> 0.876 (2000k); Pythia L6 0.620 (0) -> 0.814 (step 4000, ~77% at 3%) -> 0.872.
Paper text verified (2512.18792v2 App. A.1): sentiment uses "B=100 random reinitializations" (which weights
is not stated there; Fig. 1 uses a fully randomised BERT); "none are statistically distinguishable" refers to
pretrained vs random reinitializations. The POS paragraph already states that embedding information
"survives a pass through random layers" and that "the quantity of interest is the pretrained model's
increment over it"; the Pythia paragraph notes random blocks lower readout from layer 0 (R2 0.45 -> 0.38)
yet reads beating that null as encoding space "beyond the geometry inherent in the embeddings".

### Phase 0d confirmatory plan: FROZEN 2026-11-30 (before any test-split text is touched)
Purpose: check the exploratory 0b/0c pattern on texts never used for any choice.
- **Data:** IMDb **test** split (disjoint from every exploratory text, all of which came from train), balanced
  500/500, sampling seed 0. File names now carry the split (`_train_` / `_test_`); old files renamed.
- **Models / probe:** the 4 models; review 512 tokens, scaler, C=0.01, same 10-fold scheme.
- **Test A (primary):** blocks null, B=100, MC p, **max-T across layers 1-12** (Westfall-Young, FWER;
  layer 0 excluded, identical by design). BH printed as secondary.
- **Test B:** baselined gain of layer L over layer 0, paired bootstrap over texts (10,000, seed 0),
  one-sided p, BH over layers 1-12; gain + 95% CI always reported.
- **Verdict (code: `verdict_for`):** A fails -> DEAD SALMON; A and B pass -> ADDS; A passes, B fails and
  the one-sided 95% upper bound of the gain < **0.02** -> NO MEANINGFUL GAIN (equivalence shown); otherwise
  UNDETERMINED. The exploratory label KEEPS is retired (it mixed the last two).
- **Also reported, not in the verdict:** Hewitt et al. 2021 conditional probing gain ([L0; L] vs L0);
  discordant counts (texts only L gets right / only L0 gets right); per-text correctness saved (.npz).
- **H1 (primary):** in all 4 models, layers 5-11 are ADDS (exploratory intersection). Reported per cell;
  if any of the 28 cells fail, report which. No re-tuning.
- **H2 (secondary):** in >= 2 of 4 models, at least one layer passes A but is NO MEANINGFUL GAIN
  (i.e. the null test alone credits a layer with shown-negligible gain).
- **H3 (descriptive):** conditional and baselined gains agree in sign at layers 5-11.
- After the freeze, code changes are bug fixes only, each logged here with its reason.

#### Exploratory (train) data relabelled under the frozen rules (log `logs/phase0c_gain_v2.log`)
| model | DEAD SALMON | UNDETERMINED | NO MEANINGFUL GAIN | ADDS |
|---|---|---|---|---|
| bert-base-uncased | 1-3 | 4 | - | 5-12 |
| roberta-base | 1-2 | 3 | - | 4-12 |
| gpt2 | 1-2 | 3-4 | - | 5-12 |
| EleutherAI/pythia-160m | - | 12 | 1-3 | 4-11 |
- Only Pythia L1-3 show equivalence (gain shown < 0.02); the other ex-"KEEPS" layers are UNDETERMINED.
- Discordant counts: even no-gain layers change WHICH texts are right (BERT L4: 60 texts only L4 gets right,
  50 only L0 gets right). So "kept the same information" was never supported; "different, equally good" fits.
- Conditional probing agrees in sign with the baselined gain at layers 5-11 in all 4 models (exploratory H3).
- Post-freeze log 2026-11-30: no analysis-code changes. Dashboard only: split toggle + Verdicts tab reading the
  frozen rules (JS max-T/verdicts mirror Python: 0 mismatches over 52 exploratory layer verdicts).

### Phase 0d confirmatory results (IMDb TEST split, 2026-11-30; log `logs/phase0d_confirm.log`, 0 failed steps)
Frozen rules above, applied unchanged. B=100 (p-floor 0.0099), max-T for A, BH bootstrap for B, margin 0.02.
| model | layer 0 acc | DEAD SALMON | NO MEANINGFUL GAIN | UNDETERMINED | ADDS | peak gain over L0 |
|---|---|---|---|---|---|---|
| bert-base-uncased | 0.816 | 1-4 | - | 5-6 | 7-12 | +0.057 (L11) |
| roberta-base | 0.826 | - | - | - | 1-12 | +0.089 (L7) |
| gpt2 | 0.821 | 1 | 2 | 3-4 | 5-12 | +0.065 (L9) |
| EleutherAI/pythia-160m | 0.842 | - | 1-3 | 4-8, 10-12 | 9 | +0.039 (L9) |

| hypothesis | result |
|---|---|
| **H1 (primary): layers 5-11 ADDS in all 4 models** | **FAILS: 20/28 cells.** Misses: BERT L5-6; Pythia L5-8, L10-11 (all UNDETERMINED, none DEAD SALMON) |
| H2: >= 2 models have a layer passing A with shown-negligible gain | **HOLDS:** GPT-2 L2, Pythia L1-3 |
| H3: conditional and baselined gain agree in sign, L5-11 | **HOLDS: 28/28** |

- Train (exploratory) vs test: H1 28/28 -> 20/28; H2 failed -> holds. Small gains (+0.01 to +0.03) flip between
  splits at n=1000; the knife-edges are BERT L5-6 (+0.014) and Pythia L7 (+0.027, 95% CI above 0 but BH p_B 0.060).
- Pythia L1 passes test A (p_A 0.030) while being significantly WORSE than its own layer 0 (gain -0.027,
  CI [-0.046, -0.008]): the clearest case of the null test alone crediting a layer.
- Dashboard JS verdicts/hypotheses match the Python output for the test split (20/28, H2 GPT-2 + Pythia, 28/28).
- UNVERIFIED: why RoBERTa adds from L1 and Pythia barely adds at all (training data, objective, tokenizer: untested).

### Phase 0e: does more data resolve the UNDETERMINED cells? PRE-REGISTERED 2026-11-30, EXPLORATORY
Phase 0d stands as recorded (H1 failed); nothing here can rescue it.
- **Grid:** 4 models x n in {5000, 10000} IMDb TEST reviews (nested: same shuffle, n=1000 subset of 5000 subset of 10000).
  Same probe (review 512, scaler, C=0.01, 10 folds), same frozen verdict rule and margin 0.02.
- **Test B** recomputed at each n (paired bootstrap 10,000, BH over L1-12). **Test A is carried over from the
  n=1000 blocks null** (`--null-n 1000`): rerunning 100 nulls at n=10000 would cost ~32 h. Labelled as such.
- **Question:** of the 8 H1 misses + GPT-2 L3-4 + Pythia L4, L12 (all UNDETERMINED at n=1000), how many become
  ADDS, how many NO MEANINGFUL GAIN, how many stay UNDETERMINED, at each n. Report every cell.
- Code change (post-freeze, logged): `--null-n` flag; `run_gain` skips the stored-accuracy assert only when
  null n != n_texts. Regression: n=1000 test-split verdicts reproduce unchanged.

### Phase 0f: label shuffle + early checkpoints on the TEST split. PRE-REGISTERED 2026-11-30, DESCRIPTIVE
Same settings as Phase 0d (test split, n=1000, review 512, scaler, C=0.01, B=100, same folds). Not part of H1-H3.
- **Label shuffle, 4 models:** sanity check; passes if the pretrained probe beats all 100 shuffles at every layer
  and the shuffled probes average 0.50 +/- 0.02 (as on train).
- **Early checkpoints** (BERT via MultiBERTs seed 0, 8 steps; Pythia-160M, 6 steps): descriptive curve, no p-value.
  Replication check: per checkpoint, best-layer accuracy test vs train; |diff| <= 0.02 = replicates. Report every step.

### Design review 2026-11-30 (all recommendations adopted)
Phase 0d record above is unchanged and stands (H1 fails 20/28, H2 holds, H3 holds 28/28). Flaws found in what came after:
| # | flaw | consequence |
|---|---|---|
| 1 | ADDS = "gain > 0 significant" while NO MEANINGFUL GAIN uses the 0.02 margin | verdicts drift to ADDS as n grows (RoBERTa L1 at 5K: +0.011 [+0.004, +0.018] = ADDS, wholly inside the margin) |
| 2 | Phase 0e grew the probe's training set with n, and took test A from 1K texts and test B from 5K/10K | 0e mixes power with a different probe; breaks rule 5 (paired). **0e is CONFOUNDED BY DESIGN, not evidence** |
| 3 | H1 (28-cell conjunction) frozen without a power check | BERT L5: gain +0.014 vs SE ~0.011 (z ~1.2); failure was likely |
| 4 | 0f replication band (|train - test| <= 0.02) below sampling noise (SE ~0.016 at n=1000) | ~1 in 5 false misses. **Phase 0f WITHDRAWN before running** (queue cancelled) |
| 5 | Exploratory/confirmatory/scale-up/sanity shown as one grid | dashboard confusion; they are separate studies |
- Correction: earlier claim "every watched 0e cell passed A at the floor" was wrong (BERT L5 p_A 0.0198, still < 0.05).
- Free check (exploratory, same 1000 test texts, BERT): probes fit on 9000 vs 900 texts raise layer-0 acc 0.816 -> 0.855 and
  lower the gain at 10 of 12 layers (0 higher; e.g. L5 +0.014 -> -0.005, L12 +0.056 -> +0.034). No single layer's change is
  significant (all 95% CIs include 0): suggestive that probe size shifts the gain, UNVERIFIED.
- Holdout budget: IMDb test positions 0-4999 per class (10K reviews) touched; 5000-12499 per class (15K) reserved.

### Phase 0g: learn on design, grade on fresh reviews. Decisions 2026-11-30
- **Protocol:** every probe (real model, each random model, each label shuffle, each checkpoint) is fit ONCE per layer on
  the 1000 design reviews (IMDb train, seed 0, positions 0-499 per class; no CV) and graded on the SAME N fresh reviews.
  Tests A and B both come from those graded reviews (paired). Same probe settings (review, 512 tokens, scaler, C=0.01).
- **Verdict (margin both sides, delta = 0.02 kept):** A fails -> DEAD SALMON; gain > delta (bootstrap, BH over L1-12) -> ADDS;
  gain < delta (same) -> NO MEANINGFUL GAIN; else UNDETERMINED. Gain + 95% CI always printed. Code: `verdict_g`, `--holdout`.
- **N:** the smallest N giving 80% power (one-sided alpha 0.05/12) from the rehearsal's discordant rates; fixed before the official run.
- **Hypotheses for the official run:** primary = H2 form (the random-layer test alone credits layers whose gain is shown < delta);
  secondary = only named cells the power table says are detectable; everything else descriptive. No 28-cell conjunction.
- **Shuffle:** inside every run (100 label permutations of the design labels; pass = beats all at every layer, mean 0.50 +/- 0.02).
  **Checkpoints:** curves with 95% CIs, no pass/fail band.
- **Stages:** (a) free check: done above; (b) rehearsal on unused IMDb-train reviews; (c) freeze rules + N; (d) one official run
  on IMDb test positions >= 5000 per class (code asserts this).

#### Stage b rehearsal: PRE-REGISTERED 2026-11-30. NOT EVIDENCE (pipeline, timing, heat, power inputs)
- Eval: IMDb train, positions 500-1499 per class (n=2000, disjoint from design; code asserts no overlap). Note: seed-1/2 layer-0
  rechecks drew other train shuffles, so a few of these reviews may have been seen; irrelevant for a rehearsal.
- 4 models; B=20 random-layer models (floor 0.048, enough to exercise the code; official run uses 100); 100 label shuffles;
  checkpoints for BERT and Pythia. Throttled (paused 10 s of every 15). Outputs: per-model time, verdict table, power table.

#### Stage b rehearsal RESULTS (2026-11-30, done 18:28) — NOT EVIDENCE (train split, B=20)
Eval: IMDb train positions 500-1499/class (n=2000); B=20 random-layer models (floor 0.0476); 100 shuffles; ckpts BERT+Pythia.
| model | DEAD | NMG | UNDETERMINED | ADDS | shuffle |
|---|---|---|---|---|---|
| BERT | 1-4 | 6 | 5, 7, 8 | 9-12 | PASS (0.497) |
| RoBERTa | 1-2 | - | 3 | 4-12 | PASS |
| GPT-2 | 1-2 | 3 | 4-6 | 7-12 | PASS (0.497) |
| Pythia | - | 1-3 | 4-12 | - | PASS (0.497) |
Primary-hypothesis cells (pass A, gain shown < delta) and N@80%: BERT L6 5,420; GPT-2 L3 4,064; Pythia L1 1,640, L2 3,238, L3 3,512.
Checkpoints: BERT 0.730 -> 0.859, Pythia 0.725 -> 0.851 (ckpt_0 ~0.73 in both, UNVERIFIED cause).

### Phase 0g OFFICIAL RUN — FROZEN 2026-11-30 (N=6000, throttle 75%)
- Eval: IMDb **test** positions 5000-7999 per class (`--split test --offset 5000 --n-texts 6000`); positions >= 8000/class untouched.
- Design: 1000 IMDb train reviews (positions 0-499/class, seed 0), one probe per layer, C=0.01, scaler, review unit, 512 tokens.
- Nulls: B=100 random-layer models (random_000..099, embeddings kept), max-T, floor 1/101; 100 label shuffles; checkpoints for BERT and Pythia.
- Rules: verdict_g as coded (UNDERPOWERED / DEAD SALMON p_A>=0.05 / ADDS BH p_above<0.05 / NO MEANINGFUL GAIN BH p_below<0.05 / UNDETERMINED), delta=0.02.
- Primary hypothesis: at least one layer that passes A AND is NO MEANINGFUL GAIN, in >= 2 of 4 models (rehearsal candidates: BERT L6, GPT-2 L3, Pythia L1-3).
- Batching: 10 rounds; round r runs `--n-null 10r` for all 4 models (round 1 also does shuffles + ckpts). Seeds = index, so no model repeats.
  No interim verdict tables (`--no-report`), no stopping early; the report is read once, after round 10.
- Amendment before any data (2026-11-30 20:05): 2 eval reviews are exact copies of design reviews (IMDb cross-split duplicates, both negative); they are dropped, so eval n = 5998. The file name keeps n6000.

### Phase 0g OFFICIAL RESULTS — unsealed 2026-12-02 07:59 (report run once, after round 10)
Full report: `results/holdout/phase0g_official_report.txt`. 400/400 random-layer models, 0 errors, layer-0 integrity held for all 400.

**Primary hypothesis HOLDS in 4/4 models** (needed >= 2): every model has layers that pass test A (max-T vs 100 dead salmon)
yet add confidently less than 2 points over the embeddings. **3/4 without any knife-edge cell** (RoBERTa counts only via L1, p_below 0.0384).

| Model | DEAD SALMON | NO MEANINGFUL GAIN (passes A) | UNDETERMINED | ADDS | label shuffle |
|---|---|---|---|---|---|
| BERT | 1-2 | **3, 4, 5** | 6, 7 | 8-12 | PASS (max 0.570) |
| RoBERTa | – | **1** | 2 | 3-12 | PASS (max 0.575) |
| GPT-2 | – | **1, 2, 3** | 4, 5 | 6-12 | PASS (max 0.575) |
| Pythia-160M | – | **1, 2** | 3 | 4-12 | PASS (max 0.566) |

- Knife-edges (report, don't lean on): GPT-2 L1 p_A = 0.0495; RoBERTa L1 p_below = 0.0384; BERT L3 p_A = 0.0297.
- BERT L6 (+0.021) and RoBERTa L2 (+0.022) sit on the margin: N@80% 3.3M / 512k reviews, so no feasible N resolves them.
  Other UNDETERMINED cells would need ~21k-184k reviews (BERT L7 21k).
- Rehearsal candidates: GPT-2 L3 and Pythia L1-2 confirmed NMG; BERT L6 (the cell N=6000 was sized for) and Pythia L3 UNDETERMINED.
- Best accuracies: BERT 0.868 (L10), RoBERTa 0.909 (L8), GPT-2 0.882 (L8), Pythia 0.865 (L7); layer 0 0.806-0.825.
- Checkpoint curves (descriptive, no p): fully random checkpoints (BERT 0k, Pythia 0) already score 0.72-0.73 at L0;
  best layer moves from L0 to deep layers as training proceeds (Pythia by step 4000, BERT by 20k).
- Versus the rehearsal (train split, 20 salmon, not evidence): BERT "DEAD 1-4" became DEAD 1-2 + NMG 3-5; RoBERTa/GPT-2
  early layers moved from DEAD to NMG; Pythia L4-12 from UNDETERMINED to ADDS. Causes (more nulls, larger N, different
  reviews) UNVERIFIED.
  Later reading (2026-12-15): the tealeaves library calls a layer that beats every null but fails after the correction
  UNDERPOWERED (rule 3), so these rehearsal DEAD cells read UNDERPOWERED there: BERT L4, GPT-2 L2, RoBERTa L1-2. No official B=100 cell changes.
- Meaning: the null-model test alone (test A) credits 1-3 early layers per model whose gain over the embeddings is confidently < 2 points.
  (RoBERTa L1's gain +0.010 is above zero, so "less than 2 points", not "nothing"). Test B is needed for a "this layer encodes sentiment" claim. Paper's own conclusions: still "not reproduced; setup unmatched; unresolved".
- Deviations (no rule or N changed after any of them): RoBERTa's real-model accuracy was quoted once mid-run by mistake;
  round 3 ran slowly while the machine slept (sleep then disabled); speed benchmarks shared the GPU during round 8.

### Post-freeze bug fixes, 2026-12-02
No recorded result changes: `--report-only` output for the four official Phase 0g models is byte-identical before and after.
| fix | reason |
|---|---|
| `max_t`: a layer whose nulls are all equal is p 1 only if the trained score does not beat them; a leave-one-out sd of 0 gives that null z = -inf | before, a trained model far above constant nulls was DEAD SALMON, and one differing null among equal ones got z = +inf and raised every layer's p |
| `verdict_for` (report_gain) gets the UNDERPOWERED guard; `verdict_g` and `report()` test `p_floor >= 0.05` | with B <= 19 nothing can pass, so the rule "underpowered, never dead salmon" applies |
| `run_gain` saves the per-text correctness before the stored-accuracy check | a missing blocks file threw away the whole forward pass |
| `done_models` skips a torn last JSONL line | a killed run made every resume crash |
