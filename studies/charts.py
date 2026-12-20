"""Every study's charts, drawn to one spec (studies/README.md, "Charts") from the committed result files, with verdicts
from the library. Standard library and numpy only; the SVGs land in studies/<phase>/charts/.

    uv run python studies/charts.py
"""
from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path

import numpy as np

from tealeaves import Preregistration, ProbeScores, judge
from tealeaves.core.contracts import LayerVerdict, Verdict
from tealeaves.core.sanity import shuffle_sanity


def color(v: Verdict) -> str:
    """A verdict's colour; these colours mean a verdict and nothing else (studies/README.md, "Charts")."""
    return {Verdict.ADDS: "#1a9850", Verdict.NO_MEANINGFUL_GAIN: "#e08b00", Verdict.UNDETERMINED: "#8c8c8c",
            Verdict.DEAD_SALMON: "#d73027", Verdict.UNDERPOWERED: "#5e81ac", Verdict.REFERENCE: "#4a4a4a"}[v]


def letter(v: Verdict) -> str:
    """The letter a grid cell carries, so colour is never the only signal."""
    return {Verdict.ADDS: "A", Verdict.NO_MEANINGFUL_GAIN: "N", Verdict.UNDETERMINED: "U", Verdict.DEAD_SALMON: "D",
            Verdict.UNDERPOWERED: "P", Verdict.REFERENCE: "0"}[v]


# --- data -----------------------------------------------------------------------------------------------------------

def phase0g(root: Path, slug: str) -> tuple[np.ndarray, tuple[LayerVerdict, ...]]:
    """(100 nulls x 13 layers, verdicts) for one model's official Phase 0g run."""
    stem = root / f"phase0/results/holdout/phase0g_holdout_{slug}_review_test_o5000_n6000_len512_scale_C0.01_s0"
    rows = {r["model"]: r["acc"] for r in map(json.loads, Path(f"{stem}.jsonl").read_text().splitlines())}
    null = np.array([a for name, a in rows.items() if name.startswith("random_")])
    return null, judge(ProbeScores.from_arrays(null, np.load(f"{stem}.npz")["correct"]))


def store(path: Path) -> tuple[dict, dict[str, np.ndarray]]:
    """A runner store: (its identity header, rows by name)."""
    head, *lines = path.read_text().splitlines()
    return json.loads(head)["identity"], {r["row"]: np.array(r["acc"]) for r in map(json.loads, lines)}


def stores(folder: Path) -> dict[tuple[str, str, str, str], Path]:
    """Every store in a folder, keyed by (model, task, null, forward)."""
    out = {}
    for path in sorted(folder.glob("*.jsonl")):
        claim = store(path)[0]["claim"]
        key = claim["adapter"]["name"], claim["task"], claim["null"], claim["adapter"]["forward"]
        if key in out:  # e.g. re-measured on another device or library version: which one to chart is the reader's call
            raise ValueError(f"two stores for {key}: {out[key].name} and {path.name}; measure elsewhere into another "
                             "--root, or remove one")
        out[key] = path
    return out


def judged(path: Path, n_null: int = 100) -> tuple[np.ndarray, tuple[LayerVerdict, ...]]:
    """(nulls x layers, verdicts) for a blocks store, judged as `tealeaves.runner.check` judges it."""
    rows = store(path)[1]
    null = np.array([rows[str(i)] for i in range(n_null)])
    return null, judge(ProbeScores.from_arrays(null, np.load(path.with_suffix(".npy"))))


def shuffle_reach(path: Path, n: int = 100) -> tuple[int, ...]:
    """Per layer, how many label shuffles reach the trained model (the sanity check of a shuffle store)."""
    identity, rows = store(path)
    rules = Preregistration.load("phase0g")
    return shuffle_sanity(rows["trained"], np.array([rows[str(i)] for i in range(n)]), rules.shuffle_tolerance,
                          chance=1 / identity["data"]["classes"]).reach


# --- drawing --------------------------------------------------------------------------------------------------------

def svg(w: float, h: float, parts: list[str], label: str) -> str:
    style = """<style>
.bg{fill:#ffffff}text{font:12px -apple-system,Segoe UI,Helvetica,Arial,sans-serif;fill:#24292f}
.grid{stroke:#d0d7de;stroke-width:1}.band{fill:#8c959f;opacity:.25}.trained{stroke:#24292f;stroke-width:2;fill:none}
.ring{stroke:#ffffff;stroke-width:2}.margin{stroke:#24292f;stroke-width:1;stroke-dasharray:4 3}.best{stroke:#24292f;stroke-width:3}
@media (prefers-color-scheme:dark){.bg{fill:#0d1117}text{fill:#e6edf3}.trained{stroke:#e6edf3}.ring{stroke:#0d1117}
.grid{stroke:#30363d}.margin{stroke:#e6edf3}.best{stroke:#e6edf3}}
</style>"""
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" role="img" '
            f'aria-label="{label}">{style}<rect class="bg" width="100%" height="100%"/>{"".join(parts)}</svg>\n')


def axes(x0: float, y0: float, w: float, h: float, title: str, lo: float, hi: float, ticks: list[float],
         fmt: str) -> tuple[list[str], Callable[[float], float], Callable[[float], float]]:
    """Axes for layers 0-12; returns the parts and the layer->x, value->y maps. The lowest tick is the axis start."""
    px: Callable[[float], float] = lambda layer: x0 + 44 + layer * (w - 56) / 12
    py: Callable[[float], float] = lambda v: y0 + 24 + (hi - v) * (h - 54) / (hi - lo)
    out = [f'<text x="{x0 + 44}" y="{y0 + 14}" font-weight="600">{title}</text>']
    for t in ticks:
        out += [f'<line class="grid" x1="{px(0)}" x2="{px(12)}" y1="{py(t)}" y2="{py(t)}"/>',
                f'<text x="{x0 + 38}" y="{py(t) + 4}" text-anchor="end">{t:{fmt}}</text>']
    out += [f'<text x="{px(i)}" y="{y0 + h - 14}" text-anchor="middle">{i}</text>' for i in range(13)]
    out.append(f'<text x="{px(6)}" y="{y0 + h}" text-anchor="middle">layer</text>')
    return out, px, py


def legend(y: float, keys: list[Verdict], extra: str = "", x: float = 44) -> list[str]:
    out = []
    for v in keys:
        name = "layer 0 (reference)" if v is Verdict.REFERENCE else v.value
        out += [f'<circle cx="{x}" cy="{y}" r="5" fill="{color(v)}"/>', f'<text x="{x + 10}" y="{y + 4}">{name}</text>']
        x += 30 + 7.5 * len(name)
    if extra:
        out.append(f'<rect x="{x}" y="{y - 7}" width="14" height="14" class="band"/><text x="{x + 20}" y="{y + 4}">{extra}</text>')
    return out


def ticks_for(lo: float, hi: float) -> tuple[float, float, list[float]]:
    """A y range padded around the data, with ticks every 0.05 or 0.1."""
    step = 0.05 if hi - lo < 0.25 else 0.1
    start, stop = np.floor((lo - 0.01) / step) * step, np.ceil((hi + 0.01) / step) * step
    return float(start), float(stop), [round(float(t), 2) for t in np.arange(start, stop + step / 2, step)]


def accuracy_panel(x0: float, y0: float, w: float, h: float, title: str, null: np.ndarray,
                   verdicts: tuple[LayerVerdict, ...]) -> list[str]:
    """The trained model's line over the band of its nulls (min to max), each layer's dot coloured by its verdict."""
    trained = np.array([v.accuracy for v in verdicts])
    lo, hi, ticks = ticks_for(min(null.min(), trained.min()), max(null.max(), trained.max()))
    parts, px, py = axes(x0, y0, w, h, title, lo, hi, ticks, ".2f")
    top = " ".join(f"{px(k)},{py(v)}" for k, v in enumerate(null.max(0)))
    bottom = " ".join(f"{px(k)},{py(v)}" for k, v in reversed(list(enumerate(null.min(0)))))
    line = " ".join(f"{px(k)},{py(v)}" for k, v in enumerate(trained))
    parts += [f'<polygon class="band" points="{top} {bottom}"/>', f'<polyline class="trained" points="{line}"/>']
    return parts + [f'<circle class="ring" cx="{px(v.layer)}" cy="{py(v.accuracy)}" r="5.5" fill="{color(v.verdict)}"/>'
                    for v in verdicts]


def panels(runs: list[tuple[str, np.ndarray, tuple[LayerVerdict, ...]]], cols: int, label: str) -> str:
    w, h = 430, 260
    parts = []
    for i, (title, null, verdicts) in enumerate(runs):
        parts += accuracy_panel((i % cols) * w, (i // cols) * h, w, h, title, null, verdicts)
    rows = -(-len(runs) // cols)
    keys = [Verdict.ADDS, Verdict.NO_MEANINGFUL_GAIN, Verdict.UNDETERMINED, Verdict.DEAD_SALMON, Verdict.REFERENCE]
    return svg(max(cols * w, 860), rows * h + 34, parts + legend(rows * h + 18, keys, "100 null models (min to max)"), label)


def gain_chart(title: str, verdicts: tuple[LayerVerdict, ...], margin: float) -> str:
    """Each layer's gain over layer 0 with its 95% interval, against the margin line (test B is one-sided)."""
    w, h = 700, 300
    lo = min(v.ci_low for v in verdicts) - 0.01
    hi = max(v.ci_high for v in verdicts) + 0.01
    ticks = [round(float(t), 2) for t in np.arange(np.floor(lo * 50) / 50, hi, 0.02)]
    parts, px, py = axes(0, 0, w, h - 20, title, ticks[0], hi, ticks, "+.2f")
    parts += [f'<line class="margin" x1="{px(0)}" x2="{px(12)}" y1="{py(margin)}" y2="{py(margin)}"/>',
              (f'<text x="44" y="{h + 18}">Dashed line: the +{margin * 100:.0f}-point margin. ADDS: the gain is confidently '
               f'above it; NO MEANINGFUL GAIN: confidently below it.</text>')]
    for v in verdicts[1:]:
        parts += [(f'<line x1="{px(v.layer)}" x2="{px(v.layer)}" y1="{py(v.ci_low)}" y2="{py(v.ci_high)}" '
                   f'stroke="{color(v.verdict)}" stroke-width="2"/>'),
                  f'<circle class="ring" cx="{px(v.layer)}" cy="{py(v.gain)}" r="5.5" fill="{color(v.verdict)}"/>']
    keys = [Verdict.ADDS, Verdict.NO_MEANINGFUL_GAIN, Verdict.UNDETERMINED, Verdict.DEAD_SALMON]
    return svg(w, h + 28, parts + legend(h - 6, keys), f"{title}, with 95% intervals and the margin")


def verdict_grid(title: str, rows: list[tuple[str, tuple[Verdict, ...], int | None]]) -> str:
    """One row per claim, one cell per layer 1-12: verdict colour plus its letter; a ring marks the paper's best layer."""
    cw, ch, left, top = 44, 30, 150, 40
    parts = [f'<text x="{left}" y="18" font-weight="600">{title}</text>']
    parts += [f'<text x="{left + (k - 0.5) * cw}" y="{top - 6}" text-anchor="middle">L{k}</text>' for k in range(1, 13)]
    for r, (name, verdicts, best) in enumerate(rows):
        y = top + r * ch
        parts.append(f'<text x="{left - 10}" y="{y + ch / 2 + 4}" text-anchor="end">{name}</text>')
        for k, v in enumerate(verdicts[1:], 1):
            x = left + (k - 1) * cw
            ring = ' class="best"' if k == best else ""
            parts += [f'<rect x="{x + 1}" y="{y + 1}" width="{cw - 2}" height="{ch - 2}" rx="4" fill="{color(v)}"{ring}/>',
                      (f'<text x="{x + cw / 2}" y="{y + ch / 2 + 4}" text-anchor="middle" '
                       f'style="fill:#ffffff;font-weight:600">{letter(v)}</text>')]
    y = top + len(rows) * ch + 22
    keys = [Verdict.ADDS, Verdict.NO_MEANINGFUL_GAIN, Verdict.UNDETERMINED, Verdict.DEAD_SALMON]
    parts += legend(y, keys, x=left)
    parts.append(f'<text x="{left}" y="{y + 24}">Letters repeat the colour: A, N, U, D. Outlined cell: the paper\'s best layer.</text>')
    return svg(left + 12 * cw + 20, y + 36, parts, title)


# --- the studies ----------------------------------------------------------------------------------------------------

def phase0(root: Path) -> dict[str, str]:
    models = {"bert-base-uncased": "BERT", "roberta-base": "RoBERTa", "gpt2": "GPT-2", "pythia-160m": "Pythia-160M"}
    runs = [(name, *phase0g(root, slug)) for slug, name in models.items()]
    return {"accuracy_vs_null.svg": panels(runs, 2, "Phase 0g: probe accuracy per layer, trained model vs 100 nulls"),
            "bert_gain_over_layer0.svg": gain_chart("BERT: gain over layer 0 (the word embeddings)", runs[0][2], 0.02)}


def phase1(root: Path) -> dict[str, str]:
    found = stores(root / "phase1/stores")
    runs = [(title, *judged(found["bert-base-uncased", task, "blocks", forward]))
            for title, task, forward in (("Known-real: sentiment", "imdb_sentiment", "padded"),
                                         ("Fake 1: contains 'bad'", "imdb_contains_bad", "bucketed_fp16"),
                                         ("Fake 2: random labels", "imdb_random_labels", "bucketed_fp16"))]
    return {"accuracy_vs_null.svg": panels(runs, 2, "Phase 1: trained BERT vs 100 nulls on one real claim and two fakes")}


def phase2(root: Path) -> dict[str, str]:
    """BERT's verdict grid; each claim is (task, its short name, Jawahar et al.'s best layer)."""
    claims = {"sentence_length": ("SentLen", 3), "tree_depth": ("TreeDepth", 6), "top_constituents": ("TopConst", 7),
              "bigram_shift": ("BShift", 9), "past_present": ("Tense", 9), "subj_number": ("SubjNum", 6),
              "obj_number": ("ObjNum", 7), "odd_man_out": ("SOMO", 12), "coordination_inversion": ("CoordInv", 9)}
    found = stores(root / "phase2/stores")
    rows = []
    for task, (name, best) in claims.items():
        verdicts = [v.verdict for v in judged(found["bert-base-uncased", task, "blocks", "padded"])[1]]
        reach = shuffle_reach(found["bert-base-uncased", task, "label_shuffle", "padded"])
        assert not any(reach[k] and verdicts[k] in {Verdict.ADDS, Verdict.NO_MEANINGFUL_GAIN, Verdict.UNDETERMINED}
                       for k in range(13)), f"{task}: a shuffle voids a credited layer; the grid would need a mark"
        rows.append((name, tuple(verdicts), best))
    return {"bert_verdicts.svg": verdict_grid("BERT, 9 SentEval claims: verdict per layer (100 nulls each)", rows)}


def main() -> None:
    root = Path(__file__).parent
    for phase, draw in (("phase0", phase0), ("phase1", phase1), ("phase2", phase2)):
        out = root / phase / "charts"
        out.mkdir(exist_ok=True)
        for name, text in draw(root).items():
            (out / name).write_text(text)
            print(f"studies/{phase}/charts/{name}")


if __name__ == "__main__":
    main()
