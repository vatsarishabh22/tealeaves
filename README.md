# tealeaves

**Does your interpretability finding beat a dead salmon?**

In 2009 an fMRI study found "brain activity" in a dead salmon shown photos of people: the statistics were not corrected
for the thousands of tests they ran. [Méloux et al.](https://www.alphaxiv.org/abs/2512.18792) argue that AI
interpretability has the same problem. A probe that reads "sentiment" out of layer 8 proves little until you run the
same probe on a model that never learned anything and see a clear gap.

tealeaves runs that comparison for probing claims ("layer X encodes Y"), with the statistics done properly, and gives
each layer a verdict.

## The idea in one picture

```mermaid
flowchart LR
    T["Trained model<br/>(e.g. BERT)"] --> P["Same probe, same texts<br/>accuracy per layer"]
    N["100 dead salmon<br/>same model, blocks re-initialised,<br/>embeddings kept"] --> P
    P --> A{"Test A<br/>does the layer beat<br/>every dead salmon?"}
    P --> B{"Test B<br/>does it add over the<br/>embeddings (layer 0)?"}
    A --> V["Verdict per layer"]
    B --> V
```

A layer must pass both. Test A alone is not enough: an untrained network keeps the word embeddings, and a probe can
read a lot from words alone.

## What it found

On IMDb sentiment (5,998 held-out test reviews, 100 dead salmon per model), BERT's deep layers are far above every
null, while its early layers sit inside the null band:

```mermaid
%%{init: {"themeVariables": {"xyChart": {"plotColorPalette": "#257de0, #f47230, #00b894"}}}}%%
xychart-beta
    title "BERT, IMDb test: trained (blue) vs best null (orange) vs average null (green)"
    x-axis "layer" [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]
    y-axis "accuracy (axis starts at 0.76)" 0.76 --> 0.88
    line [0.809, 0.806, 0.807, 0.808, 0.812, 0.817, 0.830, 0.838, 0.845, 0.863, 0.868, 0.865, 0.863]
    line [0.809, 0.810, 0.808, 0.807, 0.804, 0.802, 0.801, 0.798, 0.795, 0.794, 0.793, 0.791, 0.790]
    line [0.809, 0.804, 0.800, 0.796, 0.793, 0.791, 0.789, 0.787, 0.784, 0.781, 0.779, 0.777, 0.775]
```

The finding across four models: **the null test alone credits 1 to 3 early layers per model whose gain over the
embeddings is confidently less than 2 points.** Test B is what catches them.

```mermaid
%%{init: {"themeVariables": {"xyChart": {"plotColorPalette": "#257de0"}}}}%%
xychart-beta
    title "Layers that pass the null test but add less than 2 points"
    x-axis ["BERT", "RoBERTa", "GPT-2", "Pythia-160M"]
    y-axis "layers (of 12)" 0 --> 4
    bar [3, 1, 3, 2]
```

| Model | DEAD SALMON | NO MEANINGFUL GAIN | UNDETERMINED | ADDS |
|---|---|---|---|---|
| BERT | L1-2 | L3-5 | L6-7 | L8-12 |
| RoBERTa | none | L1 | L2 | L3-12 |
| GPT-2 | none | L1-3 | L4-5 | L6-12 |
| Pythia-160M | none | L1-2 | L3 | L4-12 |

The paper's own figure marks every BERT layer "not distinguishable". We did not reproduce that; the setups differ and
the cause is unresolved. Details in [studies/phase0](studies/phase0/README.md).

## The verdicts

| Verdict | Meaning |
|---|---|
| ADDS | Beats the nulls and adds confidently more than 2 points over layer 0 |
| NO MEANINGFUL GAIN | Beats the nulls, but adds confidently less than 2 points over layer 0 |
| UNDETERMINED | Beats the nulls; the gain cannot be told apart from 2 points |
| DEAD SALMON | Does not beat the nulls |
| UNDERPOWERED | Too few nulls to ever pass, or beats every null but fails only after the correction across layers |

Every p-value is printed with its floor, `1/(B+1)` (0.0099 with 100 nulls), and the correction across the 13 layers is
max-T. The rules are fixed in a preregistration file before any run (`src/tealeaves/preregistrations/phase0g.json`).

## Does the tool catch a fake?

Before trusting it on other people's claims, we pointed it at one claim we know is real and two fakes we planted.
Every criterion was fixed before the first run.

| Check | Result |
|---|---|
| Known-real: BERT sentiment | ADDS at L8-12, each above all 100 nulls (z +13.0 to +15.7) |
| Fake 1: "contains the word *bad*" | No layer ADDS; every layer falls below the nulls |
| Fake 2: random labels | No layer ADDS; the label-shuffle sanity check fails, as it should |
| Too few nulls (10) | UNDERPOWERED, never DEAD SALMON |
| Fast GPU mode | At most 2 of 5,997 texts flip per layer; no verdict changes |

Charts and per-layer tables: [studies/phase1](studies/phase1/README.md).

## Quickstart

```bash
git clone https://github.com/vatsarishabh22/tealeaves.git && cd tealeaves
uv sync                 # Python 3.11+; installs the library, torch, transformers, datasets and the dev tools
uv run pytest           # 131 offline tests, no downloads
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

```mermaid
flowchart LR
    P0["studies/phase0<br/>reproduce the paper,<br/>find what test A misses"] --> P1["studies/phase1<br/>the library passes a real claim<br/>and catches two fakes"]
    P1 --> P2["Phase 2 (next)<br/>audit ~10 published<br/>probing claims"]
```

| Study | Start with | Then |
|---|---|---|
| [Phase 0](studies/phase0/README.md) | "Phase 0g OFFICIAL RESULTS" (the table above) | "Run 5" (the Phase 0 gate run); every earlier stage is kept, preregistration included |
| [Phase 1](studies/phase1/README.md) | The pass/fail table at the top | "How one check works", then one section per run |

## Repo map

| Path | What |
|---|---|
| `src/tealeaves/core/` | Statistics only, no torch: p-values, max-T, the gain test, the verdict policy, the sanity check |
| `src/tealeaves/adapters/` | Models, forward modes, null models, tasks, probes; each a pluggable strategy |
| `src/tealeaves/runner/` | `check()` and `sanity()`: measure row by row into a store that resumes after a crash |
| `studies/phase0/` | The frozen Phase 0 script (`run.py`), its results and README |
| `studies/phase1/` | The gate script, its measured stores and README |
| `tests/` | Offline tests, equivalence with Phase 0, and one planted defect per rule |

## Where we are

| Phase | Gate | Status |
|---|---|---|
| 0 Reproduce | BERT layer 0 within 0.02 of the paper's accuracy | Met |
| 1 Tool core | Passes a known-real claim and flags a planted fake | Met |
| 2 Audit | Verdicts for ~10 published probing claims x 3 models, from one command | Next |
| 3 Ship | A stranger installs it and gets the same verdicts | Later |

Scope for v1: linear probes on small models (BERT, RoBERTa, GPT-2, Pythia-160M). Not yet: sparse autoencoder features,
circuits, attribution.

## Papers we read

| Paper | How it relates |
|---|---|
| Méloux et al. 2025, [The Dead Salmons of AI Interpretability](https://www.alphaxiv.org/abs/2512.18792) | The question and the test (Monte-Carlo p against null models); our Phase 0 reproduces its IMDb probe |
| Dubey & Wadhwa 2026, Dead Salmons Have a False-Positive Rate ([OpenReview](https://openreview.net/forum?id=obqyrKfUXH), [NeurIPS page](https://neurips.cc/virtual/2026/165992), [code](https://github.com/punctualprocrastinator/dead-salmon-fpr)) | Concurrent work on a calibrated null-model test. We have read the abstract and the code's README, not the paper |
| Aswal et al. 2026, [Is AI Interpretability Out of Control?](https://www.alphaxiv.org/abs/2612.10031) | Audits 1,993 papers; the missing untrained-network control is the most common gap. A source for Phase 2 claims |
| Wu 2026, [Null Controls Are Necessary but Not Sufficient](https://www.alphaxiv.org/abs/2610.22445) | Passing a null control is not enough, in another setting; the same lesson as our test B |
| Hewitt et al. 2021, [Conditional probing](https://www.alphaxiv.org/abs/2109.09234) | Measuring information beyond a baseline; we report conditional gain as a second column |
| Zhang & Bowman 2018, [Language Modeling Teaches You More Syntax than Translation Does](https://www.alphaxiv.org/abs/1809.10040) | Baselined probing against random encoders, the idea behind test B |
| Voita & Titov 2020, [Information-Theoretic Probing with MDL](https://www.alphaxiv.org/abs/2003.12298) | Random layers still carry layer-0 information; one reason test A alone is not enough |
| Garg 2026, [How High Is 0.6?](https://www.alphaxiv.org/abs/2610.08544) | Audits probing claims against input-only floors; the nearest precedent to our Phase 2 |
| Rahimimovassagh et al. 2026, [One Mistake, Three Layers](https://www.alphaxiv.org/abs/2611.03968) | Multiple testing when layers are correlated; why we correct across layers |
| Rahbar 2026, [Site Is Decodable Before Pretraining](https://www.alphaxiv.org/abs/2608.10295) | Negative controls for probing, in brain MRI models; the same three-way logic |
