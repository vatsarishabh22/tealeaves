# Studies

Each folder here is one study: one question, asked of real models with tealeaves, its rules fixed before the data was
seen. Every study page follows the same skeleton, so a reader who has read one can read them all.
`tests/test_study_pages.py` fails if a page leaves the skeleton.

| Study | The question | Status |
|---|---|---|
| [Phase 0](phase0/README.md) | Do sentiment probes beat 100 null models? | Done |
| [Phase 1](phase1/README.md) | Does the tool catch a fake? | Done, gate met |
| [Phase 2](phase2/README.md) | Do Jawahar et al.'s claims about BERT's layers beat 100 null models? | Done |

## Words used on every page

| Word | Meaning |
|---|---|
| Layer 0 | The word embeddings, before any transformer block. Every claim is measured against it |
| Null model | The same model with its transformer blocks re-initialised at random and its trained word embeddings kept (the "blocks" null). It has the trained model's layer 0 exactly, and has learned nothing above it. Seeds 0 to 99 |
| Label shuffle | The probe refit on the trained model with the training labels shuffled. A sanity check, not a null for the verdict |
| Test A | Does the trained model's probe beat the null models' probes at this layer? Monte-Carlo p with the +1 correction, max-T across the layers |
| Test B | Does this layer add more than 2 points of accuracy over layer 0? Paired bootstrap of the per-text results, one-sided p-values corrected across layers (Benjamini-Hochberg); the 95% interval is shown with it |
| p-floor | The smallest p-value B null models allow, 1/(B+1). With 100 nulls, 0.0099 |

**Verdicts**, checked in this order; the first that applies wins:

| Verdict | Letter | Meaning |
|---|---|---|
| UNDERPOWERED | P | Too few null models to ever pass test A, or the layer beats every null and fails only after the correction. No reading |
| DEAD SALMON | D | Fails test A: a model that learned nothing does about as well |
| ADDS | A | Passes test A, and its gain over layer 0 is confidently above +2 points (test B) |
| NO MEANINGFUL GAIN | N | Passes test A, but its gain over layer 0 is confidently below +2 points: the word embeddings already hold it |
| UNDETERMINED | U | Passes test A; test B cannot tell which side of +2 points the gain is on |

The rules (alpha 0.05, margin 0.02, 10,000 bootstrap draws, seed 0) ship with the library as the `phase0g`
preregistration.

## The skeleton

Every `studies/<phase>/README.md` has these sections, in this order, with these exact headings.

| # | Heading | What goes in it |
|---|---|---|
| 0 | `# Phase N: <a question>?` | The question the study answers, ending in a question mark |
| 1 | `## Status` | One line: done, running or paused; the gate if there is one; the answer in one sentence |
| 2 | `## The question` | The hook: the claim, the common mistake it can hide, a line asking the reader to guess. Why this test, in plain words, with its source paper |
| 3 | `## The answer` | One chart first, one line before it saying what to look at, bullets after it saying what it shows. Then the verdict table. Sub-sections (`###`) for one claim each, when there are several |
| 4 | `## The takeaway` | One bold sentence. Then what the takeaway is *not* |
| 5 | `## What this does and does not show` | Shows / does not show, as bullets. Every unchecked explanation marked UNVERIFIED |
| 6 | `## Setup` | One table: data, models, probe, null models, statistics. Words from the list above, linked here, not redefined |
| 7 | `## Reproduce` | The commands, fastest first: judge the committed results (seconds), redraw the charts, measure again (hours, with the hardware) |
| 8 | `## Files` | Where the results live and what each file holds |
| 9 | `## Preregistration` | The rules as frozen before the data, verbatim, with the date |
| 10 | `## Deviations and errata` | Every departure from the preregistration and every later correction, dated |
| 11 | `## Lab record` | Optional, last. The study as it happened, verbatim |

Text under `## Preregistration` and `## Lab record` is frozen: it is never edited, only wrapped. A correction goes in
`## Deviations and errata`.

## Writing

- **Lead with the picture.** A reader should get the answer from the chart and the bold takeaway alone.
- **Short.** One idea per paragraph, often one sentence. Bullets for definitions and lists.
- **Say what each chart shows**, in a line before it and bullets after it. Never leave a chart to speak for itself.
- **Scope the claim.** "Not reproduced; setup unmatched" rather than "refuted". Mark every unchecked explanation
  UNVERIFIED.
- **Numbers come from the committed files**, through the library, never typed from memory.
- **Cite.** Every paper a study leans on is linked where it is first used.
- **One command style:** `uv run python ...`.

## Charts

All charts are SVG files drawn by one script, [`charts.py`](charts.py), from the committed result files, with verdicts
computed by the library. Redraw them all with `uv run python studies/charts.py`.

| Element | Always drawn as |
|---|---|
| Trained model | A dark line (light in dark mode) |
| Null models | A grey band from the lowest to the highest null at each layer |
| Verdict | The colour of the dot or cell: ADDS green, NO MEANINGFUL GAIN amber, UNDETERMINED grey, DEAD SALMON red, UNDERPOWERED blue, layer 0 dark grey. These colours mean a verdict and nothing else |
| Colour alone | Never the only signal: a grid cell carries the verdict's letter, and every chart sits next to a table with the verdict names |
| Axes | The layer on x; the lowest tick is where the y axis starts |
| Both themes | A background that follows the reader's light or dark mode |
| Diagrams | How something works (a flow, a decision order) may be a mermaid flowchart. Data is never drawn in mermaid |

## Adding a study, or changing the skeleton

A new study copies the skeleton above and adds its charts to `charts.py`. A change to the skeleton is made here and in
`tests/test_study_pages.py`, and every older study page is brought into line in the same change; the test keeps the
two from drifting apart.
