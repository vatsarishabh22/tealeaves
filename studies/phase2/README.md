# Phase 2: auditing published probing claims

Jawahar, Sagot and Seddah (ACL 2019, [What does BERT learn about the structure of language?](https://aclanthology.org/P19-1356.pdf))
claim that BERT holds surface information in its low layers, syntax in the middle and semantics at the top. They probed
each layer with the SentEval tasks of [Conneau et al. 2018](https://www.alphaxiv.org/abs/1805.01070) and compared it with
**one** untrained BERT, by eye. This study tests the same claims against **100** untrained models, layer by layer, with a
second test of what each layer adds over the word embeddings, on BERT, RoBERTa and GPT-2.

## Preregistration (frozen 2026-12-15, before any null model is measured)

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
