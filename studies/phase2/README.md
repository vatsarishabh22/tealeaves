# Phase 2: Do Jawahar et al.'s claims about BERT's layers beat 100 null models?

## Status

Done (measured 2026-12-17; fast-mode check 2026-12-20). 8 of Jawahar et al.'s 9 claims beat 100 null models at the layer they name. Sentence length does not,
at any layer.

## The question

[Jawahar et al. (ACL 2019)](https://aclanthology.org/P19-1356.pdf) mapped what BERT knows, layer by layer. Surface
facts sit low, syntax in the middle, meaning at the top.

Their control was **one** untrained BERT, compared by eye.

**Guess first:** of their 9 claims, how many survive 100 null models?

They probed with the SentEval tasks of [Conneau et al. (2018)](https://www.alphaxiv.org/abs/1805.01070). We chose this
paper because its claims are per layer and its data is public. Every rule was fixed before the first null model ran.

## The answer

Each row is one claim; each cell one layer. Look at the outlined cell: the layer the paper names for that claim.

![BERT, 9 SentEval claims: verdict per layer](charts/bert_verdicts.svg)

- **The answer to the guess:** 8 of the 9 outlined cells beat the null models. 7 are green (ADDS); ObjNum's is grey
  (UNDETERMINED). 3 of the 7 are word-order tasks, where ADDS reads as "beats the null models" (below).
- **Sentence length is red at every layer.** The null models, which keep BERT's word embeddings, do as well as BERT at
  every layer: its layer 0 alone gets 0.907, above every trained layer.
- TreeDepth's top layers (11-12) and its layer 1 are DEAD SALMON too.

| Claim (their category) | Layer 0 | Best layer | At their best layer | ADDS | NO MEANINGFUL GAIN | UNDETERMINED | DEAD SALMON |
|---|---|---|---|---|---|---|---|
| SentLen (surface) | 0.907 | 0.890 (L1) | L3: 0.875, DEAD SALMON | – | – | – | 1-12 |
| TreeDepth (syntactic) | 0.328 | 0.398 (L7) | L6: 0.395, ADDS | 3-10 | – | 2 | 1, 11, 12 |
| TopConst (syntactic) | 0.523 | 0.720 (L6) | L7: 0.705, ADDS | 2-12 | – | 1 | – |
| BShift (syntactic) | 0.499 | 0.894 (L8) | L9: 0.890, ADDS | 1-12 | – | – | – |
| Tense (semantic) | 0.829 | 0.881 (L9) | L9: 0.881, ADDS | 2-12 | 1 | – | – |
| SubjNum (semantic) | 0.778 | 0.859 (L7) | L6: 0.841, ADDS | 4-12 | – | 1-3 | – |
| ObjNum (semantic) | 0.801 | 0.839 (L6) | L7: 0.832, UNDETERMINED | 6, 8 | 1, 2, 12 | 3-5, 7, 9-11 | – |
| SOMO (semantic) | 0.511 | 0.641 (L9) | L12: 0.629, ADDS | 4-12 | – | 1-3 | – |
| CoordInv (semantic) | 0.496 | 0.702 (L9) | L9: 0.702, ADDS | 2-12 | – | 1 | – |

No layer is UNDERPOWERED. Verdicts are defined once, in [the studies index](../README.md#words-used-on-every-page).

- **Label-shuffle sanity check:** shuffles reached the trained model only at layer 0, on BShift, SOMO and CoordInv,
  where layer 0 sits at chance because averaged word embeddings cannot see word order. No credited layer is voided.
- **Word-order tasks (BShift, SOMO, CoordInv):** layer 0 averages word embeddings and cannot see word order, so it
  sits at chance and "adds over layer 0" means little beyond "beats the null models" (preregistered reading 4).
- **Fast mode** (preregistered reading 7: Tense re-measured in `bucketed_fp16`): at most 2 of 6,000 sentences flip at
  any layer (limit 12) and no verdict changes. Test A's p-values are identical; test B's move by at most 0.005.
  It holds.
- **Claims with a layer that passes the null test but adds under 2 points** (the Phase 0 finding): 2 of 9, Tense (L1)
  and ObjNum (L1, L2, L12).

## The takeaway

**Under our setup, 8 of Jawahar et al.'s 9 claims beat 100 null models at the layer they name; their sentence-length
claim is not confirmed at any layer, because null models with BERT's word embeddings do just as well.**

The takeaway is not that Jawahar et al. were wrong. Our probe and sentence vector differ from theirs (Setup); a test of
their exact pipeline is planned as a separate study.

## What this does and does not show

- **Shows:** for BERT, which of the 9 claims beat 100 null models and add over the word embeddings, layer by layer,
  under the preregistered setup.
- **Does not show:** other models. Jawahar et al. studied BERT only, and so does this audit. IMDb (claim 10) is the
  Phase 0g run, re-judged on its own page, not repeated here.
- **Does not show:** a test of Jawahar et al.'s own pipeline. They used the [CLS] vector and a tuned MLP probe on
  100,000 sentences; we use the mean over tokens and a linear probe on 5,040. A short result here reads "not confirmed
  under this setup", never "refuted".
- **Does not show:** independent tests. All 9 claims share the same 100 null models, and there is no correction across
  claims (preregistered: at 100 null models it could never pass).
- Why the null models match BERT on sentence length is UNVERIFIED. A likely reading: averaging the word embeddings
  already encodes how many words there are, and the random blocks keep that.

## Setup

| | |
|---|---|
| Data | SentEval probing files at a pinned commit, SHA-256 checked. Probes fit on 5,040 training sentences; graded on 6,000 test sentences (TreeDepth 4,830). Test sentences that also appear in the training draw are dropped: SentLen 12, TreeDepth 4, TopConst 35, BShift 4, CoordInv 1, others 0 |
| Model | `bert-base-uncased` at a pinned commit |
| Probe | Mean over the sentence's tokens at each of the 13 layers (up to 128 tokens), standardised, logistic regression with C = 0.01 |
| [Null models](../README.md#words-used-on-every-page) | 100, seeds 0-99, the same 100 for all 9 claims; 100 label shuffles per claim as a sanity check |
| Statistics | Test A and test B as in [the studies index](../README.md#words-used-on-every-page), each claim corrected across its own layers |

## Reproduce

```bash
# Redraw the chart; it re-judges the committed stores with the library (seconds)
uv run python studies/charts.py

# Measure (or resume) every claim: 0.5 to 3 hours per claim for BERT on an Apple M5 Pro GPU; finished rows are kept
uv run python studies/phase2/audit.py
```

`audit.py` reuses a store only on the same setup (device and library versions are in each store's header); elsewhere it
measures again. It needs the SentEval files, which are not redistributed here: see `tealeaves.adapters.tasks`.

## Files

| Path | Holds |
|---|---|
| `stores/bert-base-uncased_<hash>.jsonl` | One store per (claim, null kind): a header naming everything that changes a row, then the trained model and null models 0-99 (or label shuffles 0-99), 13 layer accuracies each |
| `stores/bert-base-uncased_<hash>.npy` | The trained model's per-sentence correctness at each layer, which test B resamples |
| `audit.py` | Measures and judges the 9 claims on BERT, then the fast-mode check |
| `charts/` | This page's chart, drawn by `studies/charts.py` |

## Preregistration

Frozen on 2026-12-15, before any null model was measured; unchanged below.


Nothing below changes after the first null row exists. A deviation is written in the deviations list with its date.

### Claims

| # | Task | Classes | Jawahar's best BERT layer (their Table 2, trained) | Their category |
|---|---|---|---|---|
| 1 | SentLen | 6 | L3 (96.2) | surface |
| 2 | TreeDepth | 7 | L6 (41.3) | syntactic |
| 3 | TopConst | 20 | L7 (84.1) | syntactic |
| 4 | BShift | 2 | L9 (87.0) | syntactic |
| 5 | Tense | 2 | L9 (90.0) | semantic |
| 6 | SubjNum | 2 | L6 (88.1) | semantic |
| 7 | ObjNum | 2 | L7 (82.2) | semantic |
| 8 | SOMO | 2 | L12 (65.2) | semantic |
| 9 | CoordInv | 2 | L9 (78.7) | semantic |
| 10 | IMDb sentiment | 2 | not in Jawahar; the Phase 0g official run | |

WC (1000 classes) is left out. TreeDepth has 7 classes in the released files, not the 8 the paper describes.

### Data and texts

- SentEval probing files from `github.com/facebookresearch/SentEval`, commit `5d6dc117d1ac30357ddaeb7347fb5684e9b87015`,
  each checked by SHA-256 before use and never redistributed here (the data's licence is not stated):

  | File | SHA-256 |
  |---|---|
  | sentence_length.txt | `72d9a6b83fa9435d9e65caf0e693085b838b35ff59af5c4d2594afdf24c5046f` |
  | tree_depth.txt | `5d1a1a4b5a75e89d4a7cc0d98be16ea8c2c30fcc3c9d183df7dfc400f688a5ef` |
  | top_constituents.txt | `4e750c57359cf1fa6ec2fe9532d47567826183f31d61f4c374ac9bb5ee2e0925` |
  | bigram_shift.txt | `b4f445a27a44c65e0920aa186e86a263a3dc4f26486850309c90e3753d5b9132` |
  | past_present.txt | `9449a9579ad0c32dfd4a17b553f7a04df0885b1e79819daabf17a623869cc2d6` |
  | subj_number.txt | `1caa94b5e209ef3c45ef3812b452d85115213cb3ce895f77fd6db867f5e54058` |
  | obj_number.txt | `d81f6782eb30b3c3ddf5973d8ba80a821e37a3de75c1cb8635195ca2017feade` |
  | odd_man_out.txt | `8a498b438c872232e12a7a71ea8fd228df81c9be1cc4767724d6605ec08f331c` |
  | coordination_inversion.txt | `65a0d5e0c29ef9bf91b44844f39464d1a4bbbbcbe06cbaf2345c3dc3adb57954` |

- **How texts are drawn** (the loader implements exactly this): take the split's rows in file order; permute them with
  `numpy.random.default_rng(0).permutation`; group by label, labels in sorted string order, each group keeping the
  permuted order; take positions [0, n/k) of every group.
- **Design texts** (the probe learns on these): 5,040 from the `tr` split, balanced (5,040 / k per class).
- **Eval texts** (the probe is graded on these): 6,000 from the `te` split, balanced. TreeDepth: 4,830 (690 per class,
  all of its smallest test class). The `va` split is used for nothing in this study's results.
- An eval text that is also a design text is dropped with every copy, and the count is reported (`Shared.DROP`).

### Models, features, probe, nulls

- `bert-base-uncased`, `roberta-base`, `gpt2` at the commits pinned in `src/tealeaves/adapters/revisions.json`.
- Mask-aware mean over the text's tokens at each of the 13 layers (embeddings = layer 0), `max_len` 128, forward mode
  `padded` (exact). Nothing is cut: over all 989,996 `tr` and `te` rows the longest text is 70 tokens for BERT, 45 for
  RoBERTa and 43 for GPT-2.
- Linear probe: standardised features, logistic regression, C = 0.01. C is not retuned; with 5,040 design texts it
  regularises less than the same C did on Phase 0g's 1,000.
- Nulls: 100 blocks re-initialisations (embeddings kept) per model, the same 100 for all of a model's tasks, so the
  tasks of one model are not independent tests. Sanity check: 100 label shuffles.

### Statistics (unchanged: `src/tealeaves/preregistrations/phase0g.json`)

alpha 0.05, margin 0.02 (absolute, for every number of classes), reference layer 0, max-T across the 13 layers within
one claim, 10,000 bootstrap draws, seed 0, shuffle tolerance 0.02 around chance (1/k).

### How results are read

1. **Each claim on its own.** Every (task, model) pair gets its own per-layer verdict table, corrected across its 13
   layers. There is no correction across the 30 pairs: at 100 nulls the p-floor is 0.0099, and 0.0099 x 30 > 0.05,
   so a correction across claims could never pass. The number of pairs is stated beside every summary.
2. **Primary check (BERT, tasks 1-9), at Jawahar's best layer:**

   | Verdict there | Reading |
   |---|---|
   | ADDS | confirmed: beats the untrained models and adds over the word embeddings |
   | NO MEANINGFUL GAIN | the information is there beyond the untrained models, but the embeddings already hold it |
   | UNDETERMINED | beats the untrained models; whether it adds 2 points over the embeddings is not settled |
   | DEAD SALMON | not confirmed under this setup: the untrained models do as well |
   | UNDERPOWERED | no reading |

   Reported as two counts out of 9: layers that beat the untrained models (ADDS, NO MEANINGFUL GAIN, UNDETERMINED),
   and layers that also add over the embeddings (ADDS). A result short of ADDS is written "not confirmed under this
   setup", never "refuted": the setup differs from theirs (below).
3. **Secondary (every pair):** the layers that are ADDS, NO MEANINGFUL GAIN, UNDETERMINED, DEAD SALMON and
   UNDERPOWERED; and the count of pairs with at least one layer that passes the null test but adds confidently less
   than 2 points (the Phase 0g finding).
4. **Word-order tasks (BShift, SOMO, CoordInv):** layer 0 averages word embeddings and so cannot see word order; it
   sits at chance. There, test B's "adds more than 2 points over layer 0" means little beyond "beats the nulls", and
   ADDS is read that way.
5. **Label-shuffle sanity check, read per layer.** A shuffle reaching the trained model voids the claim only at a
   layer the verdict table credits (ADDS, NO MEANINGFUL GAIN or UNDETERMINED); that layer is then printed as "void:
   shuffle reached". A reach at an uncredited layer is reported, not counted against the claim: on the `va` split, before this preregistration, 12 to 55 of 100 shuffles
   reached BERT's and GPT-2's layer 0 on BShift, SOMO and CoordInv, where the trained model sits within 0.02 of chance.
6. **IMDb (claim 10)** is the Phase 0g official run (design 1,000 train-split reviews, 5,998 test-split reviews),
   re-judged from its saved files; it is not rerun at 5,040. Its BERT, RoBERTa and GPT-2 rows make up the 30 pairs;
   its Pythia-160M row is shown and not counted.
7. **Fast-mode check:** after the exact runs, Tense on BERT is measured again in `bucketed_fp16`. It holds if at most
   0.002 x 6,000 = 12 texts flip per layer and no verdict changes. (Not BShift: its test split was looked at, see
   deviations.)

### Setup differences from Jawahar et al.

| | Theirs | Ours |
|---|---|---|
| Sentence vector | the [CLS] token | mean over the text's tokens (GPT-2 has no [CLS]) |
| Probe | SentEval toolkit, tuned MLP, trained on the full `tr` split (100,000) | linear, C = 0.01, 5,040 design texts |
| Untrained baseline | one BERT, every weight random, compared by eye | 100 BERTs with blocks random and embeddings kept, Monte-Carlo p with max-T |
| Over the embeddings | not tested | test B, margin 0.02 |
| TreeDepth classes | as released (unbalanced) | balanced, 690 per class in eval |

Layer numbers match: their layers 1-12 are the outputs of the 12 encoder blocks (`all_encoder_layers` in their
`probing/extract_features.py`), which are our layers 1-12.

### Deviations

- 2026-12-15: before this preregistration, trained BERT (no nulls) was graded on the BShift `te` split at design sizes
  1,000 / 5,000 / 20,000 (best layer 0.863 / 0.895 / 0.906, layer 0 0.498), and those numbers informed the choice of
  5,040 design texts. Every later exploration used `va`.

### Expected cost

About 21 to 23 hours of model time for 9 tasks x 3 models x 100 nulls on an Apple M5 Pro, measured per null on `va`
at `max_len` 64 and multiplied out; rests taken to cool the laptop come on top.

## Deviations and errata

- 2026-12-20: RoBERTa and GPT-2 are dropped from this audit. Jawahar et al.'s claims are about BERT only; running them
  on two other models would test claims the paper never made. The audit is BERT's 9 SentEval claims, all measured
  before the decision, plus IMDb's BERT row from Phase 0g: 10 pairs, not the 30 the preregistration counts. No BERT
  rule, number or verdict changed. Whether the claims carry over to other models would be a separate study.
- 2026-12-20: the fast-mode check (preregistered reading 7) was run after the decision above, as preregistered.
- The pages call the null models "null models"; the frozen text above calls them "untrained models" or "untrained
  BERTs". They are the same blocks null: blocks re-initialised, word embeddings kept.
