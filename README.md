<h1 align="center">tealeaves</h1>

<p align="center"><b>Does your interpretability finding beat a dead salmon?</b></p>

<p align="center">
  <a href="https://pypi.org/project/tealeaves/"><img src="https://img.shields.io/pypi/v/tealeaves?label=pypi&logo=pypi&logoColor=white&color=3775A9" alt="PyPI version"></a>
  <a href="https://pypi.org/project/tealeaves/"><img src="https://img.shields.io/badge/python-3.11%20%E2%80%93%203.14-3775A9?logo=python&logoColor=white" alt="Python 3.11 to 3.14"></a>
  <a href="https://pypi.org/project/tealeaves/"><img src="https://img.shields.io/pypi/status/tealeaves?color=E37933" alt="Development status: alpha"></a>
  <br>
  <a href="https://github.com/vatsarishabh22/tealeaves/actions/workflows/ci.yml"><img src="https://img.shields.io/github/actions/workflow/status/vatsarishabh22/tealeaves/ci.yml?branch=main&label=build&logo=githubactions&logoColor=white" alt="Build status"></a>
  <a href="https://github.com/vatsarishabh22/tealeaves/blob/main/LICENSE"><img src="https://img.shields.io/badge/license-Apache%202.0-3775A9?logo=apache&logoColor=white" alt="License: Apache 2.0"></a>
  <a href="https://pepy.tech/projects/tealeaves"><img src="https://img.shields.io/pepy/dt/tealeaves?label=downloads&logo=pypi&logoColor=white&color=3775A9" alt="Total downloads from PyPI"></a>
</p>

In 2009, a dead salmon "responded" to photos in an fMRI scanner. The statistics skipped a correction.

[Méloux et al.](https://www.alphaxiv.org/abs/2512.18792) argue interpretability has the same problem. A probe reads
"sentiment" from layer 8. That proves little until a model that learned nothing scores clearly lower.

**Guess first:** of BERT's 12 layers, how many encode sentiment beyond the words themselves?

tealeaves answers that for any probing claim ("layer X encodes Y"). Every layer gets a verdict.

**The answer, from Phase 0:** 5 of 12, layers 8-12. Five more beat the null models: 3 add under 2 points, 2 are
undecided.

## The idea in one picture

![Trained model and 100 null models go through the same probe; test A and test B give a verdict per layer](https://raw.githubusercontent.com/vatsarishabh22/tealeaves/v0.1.0a2/diagrams/idea.svg)

A layer must pass both. Test A alone is not enough: a null model keeps the word embeddings, and a probe can
read a lot from words alone.

## What it found

### Phase 0: sentiment probes on four models

On IMDb sentiment (5,998 held-out test reviews, 100 null models per model), deep layers sit far above every null
model. Look at the early layers: they clear the grey band too, yet many are amber.

![Probe accuracy per layer: trained model vs 100 null models, four models](https://raw.githubusercontent.com/vatsarishabh22/tealeaves/v0.1.0a2/studies/phase0/charts/accuracy_vs_null.svg)

**The null test alone credits 1 to 3 early layers per model whose gain over the word embeddings is confidently less
than 2 points.** Test B is what catches them. The paper's own figure marks every BERT layer "not distinguishable"; we
did not reproduce that, the setups differ and the cause is unresolved. [Full study](https://github.com/vatsarishabh22/tealeaves/blob/v0.1.0a2/studies/phase0/README.md).

### Phase 2: Jawahar et al.'s 9 claims about BERT

Each row is one published claim, each cell one layer; the outlined cell is the layer the paper names.

![BERT, 9 SentEval claims: verdict per layer](https://raw.githubusercontent.com/vatsarishabh22/tealeaves/v0.1.0a2/studies/phase2/charts/bert_verdicts.svg)

**8 of the 9 claims beat 100 null models at the paper's layer; the sentence-length claim does not at any layer,** under
our setup (mean pooling, a linear probe), which differs from theirs. [Full study](https://github.com/vatsarishabh22/tealeaves/blob/v0.1.0a2/studies/phase2/README.md).

## The verdicts

Every layer gets one of five verdicts: ADDS, NO MEANINGFUL GAIN, UNDETERMINED, DEAD SALMON, UNDERPOWERED. They, the null
models and both tests are defined once, in [the studies index](https://github.com/vatsarishabh22/tealeaves/blob/v0.1.0a2/studies/README.md#words-used-on-every-page).

Every p-value is printed with its floor, `1/(B+1)` (0.0099 with 100 nulls), and the correction across layers is max-T.
The rules were frozen in each study's preregistration before its data was read, and ship with the library as
`src/tealeaves/preregistrations/phase0g.json`.

## Does the tool catch a fake?

Before trusting it on other people's claims, we pointed it at one claim we know is real and two fakes we planted.
Green appears only where the claim is real.

![Phase 1: trained BERT vs 100 null models on one real claim and two fakes](https://raw.githubusercontent.com/vatsarishabh22/tealeaves/v0.1.0a2/studies/phase1/charts/accuracy_vs_null.svg)

| Check | Result |
|---|---|
| Known-real: BERT sentiment | ADDS at L8-12, each above all 100 nulls (z +13.0 to +15.7) |
| Fake 1: "contains the word *bad*" | No layer ADDS; every layer falls below the nulls |
| Fake 2: random labels | No layer ADDS; the label-shuffle sanity check fails, as it should |
| Too few nulls (10) | UNDERPOWERED, never DEAD SALMON |
| Fast GPU mode | At most 2 of 5,997 texts flip per layer; no verdict changes |

Charts and per-layer tables: [studies/phase1](https://github.com/vatsarishabh22/tealeaves/blob/v0.1.0a2/studies/phase1/README.md).

## Quickstart

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/vatsarishabh22/tealeaves/blob/main/notebooks/quickstart.ipynb)
No install: re-judge the Phase 0 and Phase 2 results in your browser, in a few seconds.

```bash
pip install tealeaves                    # the verdict core: numpy, pydantic, scikit-learn
pip install "tealeaves[models]"          # adds torch, transformers and datasets, to measure a model end to end
```

Judge your own probe scores (no model, no download). The numbers below are made up:

```python
import numpy as np
from tealeaves import ProbeScores, judge

rng = np.random.default_rng(0)
trained = [0.70, 0.71, 0.85, 0.90]     # probe accuracy per layer; layer 0 = the word embeddings
null_mean = [0.70, 0.71, 0.72, 0.72]   # the same probe on null models, which keep the embeddings

correct = np.array([rng.random(2000) < p for p in trained])                   # (4 layers, 2000 texts) right or wrong
null = np.array([[rng.normal(m, 0.01) for m in null_mean] for _ in range(100)])  # (100 null models, 4 layers)

for v in judge(ProbeScores.from_arrays(null, correct)):
    print(v.layer, f"{v.accuracy:.3f}", v.verdict)
# 0 0.697 reference
# 1 0.719 DEAD SALMON
# 2 0.851 ADDS
# 3 0.893 ADDS
```

From a clone, with the studies' saved scores:

```bash
git clone https://github.com/vatsarishabh22/tealeaves.git && cd tealeaves
uv sync                 # Python 3.11+; installs the library, torch, transformers, datasets and the dev tools
uv run pytest           # 144 offline tests, no downloads
```

Judge saved scores (no model, under a second): the Phase 0g BERT run above, from the files in this repo.

```python
import json
import numpy as np
from tealeaves import ProbeScores, judge

stem = "studies/phase0/results/holdout/phase0g_holdout_bert-base-uncased_review_test_o5000_n6000_len512_scale_C0.01_s0"
rows = {r["model"]: r["acc"] for r in map(json.loads, open(f"{stem}.jsonl"))}
null = np.array([a for name, a in rows.items() if name.startswith("random_")])  # (100 nulls, 13 layers)
correct = np.load(f"{stem}.npz")["correct"]                                     # (13 layers, 5998 texts)

for v in judge(ProbeScores.from_arrays(null, correct)):
    print(v.layer, f"{v.accuracy:.3f}", v.verdict)   # 8 0.845 ADDS ...
```

Measure a claim end to end (model forward passes, probes, nulls) with `tealeaves.runner.check`; the Phase 1 gate
script is a worked example: `uv run python studies/phase1/gate.py --n-null 100`. On a matching setup it re-judges the
committed stores in about 25 s; anywhere else it measures from scratch (about 15 h on an Apple M5 Pro).

## Read the studies in this order

![Read the studies in order: phase0, then phase1, then phase2](https://raw.githubusercontent.com/vatsarishabh22/tealeaves/v0.1.0a2/diagrams/read_order.svg)

| Study | Start with | Then |
|---|---|---|
| [Phase 0](https://github.com/vatsarishabh22/tealeaves/blob/v0.1.0a2/studies/phase0/README.md) | The top of the page: the chart and the verdict table | "Lab record": every stage as it happened, preregistrations included |
| [Phase 1](https://github.com/vatsarishabh22/tealeaves/blob/v0.1.0a2/studies/phase1/README.md) | The top of the page: the chart and the pass/fail table | One section per check, then "How one check works" |
| [Phase 2](https://github.com/vatsarishabh22/tealeaves/blob/v0.1.0a2/studies/phase2/README.md) | The top of the page: the verdict grid | "Preregistration", then "Deviations and errata" |

Every study page has the same sections; [the studies index](https://github.com/vatsarishabh22/tealeaves/blob/v0.1.0a2/studies/README.md) says what goes in each.

## Repo map

| Path | What |
|---|---|
| `src/tealeaves/core/` | Statistics only, no torch: p-values, max-T, the gain test, the verdict policy, the sanity check |
| `src/tealeaves/adapters/` | Models, forward modes, null models, tasks, probes; each a pluggable strategy |
| `src/tealeaves/runner/` | `check()` and `sanity()`: measure row by row into a store that resumes after a crash |
| `studies/phase0/` | The frozen Phase 0 script (`run.py`), its results and README |
| `studies/phase1/` | The gate script, its measured stores and README |
| `studies/phase2/` | The audit script, its measured stores and README |
| `studies/charts.py` | Draws every study's charts from the committed results |
| `tests/` | Offline tests, equivalence with Phase 0, and one planted defect per rule |

## Where we are

| Phase | Gate | Status |
|---|---|---|
| 0 Reproduce | BERT layer 0 within 0.02 of the paper's accuracy | Met |
| 1 Tool core | Passes a known-real claim and flags a planted fake | Met |
| 2 Audit | Verdicts for Jawahar et al.'s 9 claims about BERT, from one command | Done |
| 3 Ship | A stranger installs it and gets the same verdicts | Alpha (0.1.0a2); the gate is not run yet |

Scope for v1: linear probes on small models (BERT, RoBERTa, GPT-2, Pythia-160M). Not yet: sparse autoencoder features,
circuits, attribution.

## Papers we read

| Paper | How it relates |
|---|---|
| Méloux et al. 2025, [The Dead Salmons of AI Interpretability](https://www.alphaxiv.org/abs/2512.18792) | The question and the test (Monte-Carlo p against null models); our Phase 0 reproduces its IMDb probe |
| Dubey & Wadhwa 2026, Untrained Models Pass the Chance Test: Measuring and Fixing False Positives in Interpretability ([OpenReview](https://openreview.net/forum?id=obqyrKfUXH), [code](https://github.com/punctualprocrastinator/dead-salmon-fpr)) | Concurrent work: a test against chance passes 60-100% of untrained copies; they test against 19+ copies, per layer |
| Jawahar et al. 2019, [What does BERT learn about the structure of language?](https://aclanthology.org/P19-1356.pdf) | The claims Phase 2 audits |
| Conneau et al. 2018, [What you can cram into a single vector](https://www.alphaxiv.org/abs/1805.01070) | The SentEval probing tasks Phase 2 uses |
| Aswal et al. 2026, [Is AI Interpretability Out of Control?](https://www.alphaxiv.org/abs/2612.10031) | Audits 1,993 papers; the missing untrained-network control is the most common gap. A source for Phase 2 claims |
| Wu 2026, [Null Controls Are Necessary but Not Sufficient](https://www.alphaxiv.org/abs/2610.22445) | Passing a null control is not enough, in another setting; the same lesson as our test B |
| Hewitt et al. 2021, [Conditional probing](https://www.alphaxiv.org/abs/2109.09234) | Measuring information beyond a baseline; we report conditional gain as a second column |
| Zhang & Bowman 2018, [Language Modeling Teaches You More Syntax than Translation Does](https://www.alphaxiv.org/abs/1809.10040) | Baselined probing against random encoders, the idea behind test B |
| Voita & Titov 2020, [Information-Theoretic Probing with MDL](https://www.alphaxiv.org/abs/2003.12298) | Random layers still carry layer-0 information; one reason test A alone is not enough |
| Garg 2026, [How High Is 0.6?](https://www.alphaxiv.org/abs/2610.08544) | Audits probing claims against input-only floors; the nearest precedent to our Phase 2 |
| Rahimimovassagh et al. 2026, [One Mistake, Three Layers](https://www.alphaxiv.org/abs/2611.03968) | Multiple testing when layers are correlated; why we correct across layers |
| Rahbar 2026, [Site Is Decodable Before Pretraining](https://www.alphaxiv.org/abs/2608.10295) | Negative controls for probing, in brain MRI models; the same three-way logic |
