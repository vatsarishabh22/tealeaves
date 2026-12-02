"""Phase 0: reproduce the Dead Salmons IMDb probe test (arXiv 2512.18792, Appendix A.1).

Probe each BERT layer for sentiment, then test the pretrained accuracy against
probes on randomly re-initialised BERTs (the "dead salmons").

Choices the paper does not state (kept as flags so they can be varied):
  sampling = balanced 500 pos + 500 neg from the IMDb train split, seed 0
  unit     = review (whole review, raw text) or sentence (one sentence per review,
             see review_to_sentence for the fixed split/pick rule)
  max_len  = 128 tokens
  probe    = [StandardScaler +] LogisticRegression(C), same 10 folds for every model

Models: bert-base-uncased, roberta-base, gpt2, EleutherAI/pythia-160m (--model).
Nulls (--null): full / blocks re-init (B random models), shuffle (B label permutations
on the trained model's features), checkpoint (early training checkpoints: a curve, no p).

Resumable: each model's per-layer accuracies are appended to a JSONL file;
models already in the file are skipped on rerun.
"""

import argparse
import json
import random
import re
import time
from pathlib import Path

import numpy as np
import torch
from datasets import load_dataset
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from transformers import AutoConfig, AutoModel, AutoTokenizer

DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"


MIN_WORDS = 5  # sentence unit: shorter fragments ("Wow.", "Mr.") are skipped


def review_to_sentence(review: str, rng: random.Random) -> str:
    """Fixed sentence rule: <br /> -> space, split after . ! ? + whitespace, keep
    sentences of >= MIN_WORDS words, pick one uniformly with rng (falls back to the
    longest sentence if none is long enough). Label = the review's label."""
    sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", review.replace("<br />", " ")) if s.strip()]
    long = [s for s in sents if len(s.split()) >= MIN_WORDS]
    return rng.choice(long) if long else max(sents, key=len)


def load_texts(n: int, seed: int, unit: str = "review", split: str = "train", offset: int = 0) -> tuple[list[str], np.ndarray]:
    """Balanced n reviews: per class, positions [offset, offset + n/2) of one fixed shuffle, so different
    offsets give disjoint sets and n=1000 is nested in n=5000 (Phase 0e)."""
    ds = load_dataset("stanfordnlp/imdb", split=split).shuffle(seed=seed)
    pos = ds.filter(lambda r: r["label"] == 1).select(range(offset, offset + n // 2))
    neg = ds.filter(lambda r: r["label"] == 0).select(range(offset, offset + n // 2))
    texts = list(pos["text"]) + list(neg["text"])
    if unit == "sentence":  # one sentence per review: no review straddles two folds
        rng = random.Random(seed)
        texts = [review_to_sentence(t, rng) for t in texts]
    labels = np.array([1] * (n // 2) + [0] * (n // 2))
    return texts, labels


# Early-checkpoint null: step -> (repo, revision). bert-base-uncased has no public
# intermediate checkpoints, so BERT uses MultiBERTs seed 0 (same architecture, separate run).
CHECKPOINTS = {
    "bert-base-uncased": (
        lambda s: (f"google/multiberts-seed_0-step_{s}", None),
        ["0k", "20k", "40k", "100k", "200k", "500k", "1000k", "2000k"],
    ),
    "EleutherAI/pythia-160m": (  # "pretrained" row = main = step143000
        lambda s: ("EleutherAI/pythia-160m", f"step{s}"),
        ["0", "512", "1000", "4000", "16000", "64000"],
    ),
}


def tokenize(texts: list[str], max_len: int, model_name: str) -> dict[str, torch.Tensor]:
    tok = AutoTokenizer.from_pretrained(model_name)
    if tok.pad_token is None:  # GPT-2 / Pythia: pad with EOS; the attention mask drops it from pooling
        tok.pad_token = tok.eos_token
    return tok(texts, padding=True, truncation=True, max_length=max_len, return_tensors="pt")


def embedding_state(model: torch.nn.Module) -> dict[str, torch.Tensor]:
    """Embedding weights (word, position, type, their LayerNorm) for BERT/RoBERTa
    (embeddings.*), GPT-2 (wte, wpe) and Pythia (embed_in)."""
    return {k: v for k, v in model.state_dict().items() if "embed" in k or k.split(".")[0] in ("wte", "wpe")}


def build_model(kind: str, null: str, model_name: str) -> torch.nn.Module:
    """pretrained / shuffle_*: the trained model. ckpt_<step>: an early checkpoint.
    random_* with null="full": every weight re-initialised; null="blocks": transformer
    blocks re-initialised, pretrained embeddings kept (the paper's Fig. 4 shows layer 0
    identical for pretrained and random, so this is what it used)."""
    if kind.startswith("ckpt_"):
        repo, rev = CHECKPOINTS[model_name][0](kind.removeprefix("ckpt_"))
        return AutoModel.from_pretrained(repo, revision=rev).to(DEVICE).eval()
    pretrained = AutoModel.from_pretrained(model_name)
    if kind == "pretrained" or kind.startswith("shuffle_"):
        return pretrained.to(DEVICE).eval()
    torch.manual_seed(int(kind.split("_")[1]))
    model = AutoModel.from_config(AutoConfig.from_pretrained(model_name))
    if null == "blocks":
        emb = embedding_state(pretrained)
        assert emb, f"no embedding weights found for {model_name}"
        missing = set(emb) - set(model.state_dict())
        assert not missing, missing
        model.load_state_dict(emb, strict=False)
    return model.to(DEVICE).eval()


def model_list(args: argparse.Namespace) -> list[str]:
    if args.pretrained_only:
        return ["pretrained"]
    if args.null == "checkpoint":
        return ["pretrained"] + [f"ckpt_{s}" for s in CHECKPOINTS[args.model][1]]
    prefix = "shuffle" if args.null == "shuffle" else "random"
    return ["pretrained"] + [f"{prefix}_{s:03d}" for s in range(args.n_null)]


@torch.no_grad()
def layer_features(model: torch.nn.Module, enc: dict, batch: int = 32) -> np.ndarray:
    """Mask-aware mean-pooled hidden states: shape (layers, n_texts, hidden)."""
    chunks = []
    for i in range(0, enc["input_ids"].shape[0], batch):
        part = {k: v[i : i + batch].to(DEVICE) for k, v in enc.items()}
        hs = model(**part, output_hidden_states=True).hidden_states
        mask = part["attention_mask"].unsqueeze(-1).float()
        pooled = torch.stack([(h * mask).sum(1) / mask.sum(1) for h in hs])
        chunks.append(pooled.float().cpu().numpy())
    return np.concatenate(chunks, axis=1)


def make_folds(labels: np.ndarray) -> list:
    """10 stratified folds on the TRUE labels, reused for every model and every label
    shuffle (paired design)."""
    return list(StratifiedKFold(n_splits=10, shuffle=True, random_state=0).split(np.zeros(len(labels)), labels))


def probe_accuracies(feats: np.ndarray, labels: np.ndarray, folds: list, scaler: bool = True, C: float = 1.0) -> list[float]:
    steps = [StandardScaler()] if scaler else []
    probe = make_pipeline(*steps, LogisticRegression(C=C, max_iter=2000))
    return [float(cross_val_score(probe, f, labels, cv=folds).mean()) for f in feats]


def probe_correct(feats: np.ndarray, labels: np.ndarray, folds: list, scaler: bool = True, C: float = 1.0) -> np.ndarray:
    """Per-text correctness (layers, n_texts) from out-of-fold predictions on the same folds."""
    steps = [StandardScaler()] if scaler else []
    probe = make_pipeline(*steps, LogisticRegression(C=C, max_iter=2000))
    return np.array([cross_val_predict(probe, f, labels, cv=folds) == labels for f in feats])


def gain_test(correct: np.ndarray, ref: int = 0, n_boot: int = 10_000, seed: int = 0) -> dict:
    """Test B: does layer L classify the same texts better than layer `ref`? Paired bootstrap
    over texts; one-sided p = (1 + #{boot gain <= 0}) / (n_boot + 1)."""
    diff = correct.astype(float) - correct[ref].astype(float)  # (layers, n)
    idx = np.random.default_rng(seed).integers(0, diff.shape[1], size=(n_boot, diff.shape[1]))
    boot = np.stack([d[idx].mean(1) for d in diff])  # (layers, n_boot)
    return {"gain": diff.mean(1).tolist(), "p": ((1 + (boot <= 0).sum(1)) / (n_boot + 1)).tolist(),
            "ci_lo": np.percentile(boot, 2.5, axis=1).tolist(), "ci_hi": np.percentile(boot, 97.5, axis=1).tolist(),
            "ci90_hi": np.percentile(boot, 95, axis=1).tolist(),  # one-sided equivalence bound
            # Phase 0g, margin on both sides: H0 gain <= margin (ADDS) and H0 gain >= margin (no meaningful gain)
            "p_above": ((1 + (boot <= EQUIV_MARGIN).sum(1)) / (n_boot + 1)).tolist(),
            "p_below": ((1 + (boot >= EQUIV_MARGIN).sum(1)) / (n_boot + 1)).tolist()}


def max_t(obs: np.ndarray, null: np.ndarray) -> np.ndarray:
    """Westfall-Young single-step max-T across layers (FWER). Each null's per-layer z is standardised
    against the other nulls (leave-one-out); p_L = (1 + #{k: max_l z_k,l >= z_obs,L}) / (B + 1).
    Layers where every null is identical to the trained model (sd 0, e.g. layer 0 under the blocks
    null) are excluded and get p = 1. Unlike BH, a lone true layer can reach the floor 1/(B+1)."""
    B, L = null.shape
    ok = null.std(0) > 1e-9
    sd = np.where(ok, null.std(0, ddof=1), 1.0)
    above = obs > null.max(0) + 1e-9  # post-freeze fix: beating constant nulls is not a dead salmon
    z_obs = np.where(ok, (obs - null.mean(0)) / sd, np.where(above, np.inf, -np.inf))
    zk = np.empty((B, L))
    for k in range(B):
        rest = np.delete(null, k, 0)
        rest_ok = rest.std(0) > 1e-9  # post-freeze fix: one odd null among equal ones is not +inf
        zk[k] = np.where(ok & rest_ok, (null[k] - rest.mean(0)) / np.where(rest_ok, rest.std(0, ddof=1), 1.0), -np.inf)
    mx = zk.max(1)
    return np.array([(1 + (mx >= z_obs[l]).sum()) / (B + 1) if ok[l] or above[l] else 1.0 for l in range(L)])


EQUIV_MARGIN = 0.02  # frozen 2026-11-30: a gain below 2 accuracy points is "not meaningful"


def verdict_for(p_a: float, p_b: float, ci90_hi: float, p_floor: float = 0.0) -> str:
    """Frozen verdict rule (README.md, Phase 0d plan); rule 3 guard added post-freeze."""
    if p_floor >= 0.05:
        return "UNDERPOWERED"
    if p_a >= 0.05:
        return "DEAD SALMON"
    if p_b < 0.05:
        return "ADDS"
    if ci90_hi < EQUIV_MARGIN:
        return "NO MEANINGFUL GAIN"
    return "UNDETERMINED"


def mc_p_value(obs: float, null: np.ndarray) -> float:
    """Monte-Carlo p-value with the +1 correction (Phipson & Smyth 2010)."""
    return (1 + int((null >= obs).sum())) / (len(null) + 1)


def bh_adjust(p: np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg adjusted p-values (FDR across layers)."""
    n = len(p)
    order = np.argsort(p)
    ranked = p[order] * n / np.arange(1, n + 1)
    adj = np.minimum.accumulate(ranked[::-1])[::-1].clip(max=1.0)
    out = np.empty(n)
    out[order] = adj
    return out


def default_out(null: str, model: str, unit: str, n_texts: int, max_len: int, scaler: bool, C: float, seed: int,
                split: str = "train") -> str:
    """One file per config: every result-changing knob is in the name."""
    scale = "scale" if scaler else "noscale"
    return f"studies/phase0/results/{null}/phase0_{null}_{model.split('/')[-1]}_{unit}_{split}_n{n_texts}_len{max_len}_{scale}_C{C:g}_s{seed}.jsonl"


def done_models(path: Path) -> set[str]:
    if not path.exists():
        return set()
    rows = path.read_text().splitlines()
    done = set()
    for i, line in enumerate(rows):
        try:
            done.add(json.loads(line)["model"])
        except json.JSONDecodeError:
            if i != len(rows) - 1:  # only a torn LAST line (a killed run) is skipped and redone
                raise
    return done


def run(args: argparse.Namespace) -> None:
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    texts, labels = load_texts(args.n_texts, args.seed, args.unit, args.split)
    enc = tokenize(texts, args.max_len, args.model)
    folds = make_folds(labels)
    todo = model_list(args)
    done = done_models(out)
    cache = {}  # pretrained features: computed once, reused by every label shuffle and the layer-0 check
    for i, kind in enumerate(todo):
        if kind in done:
            continue
        t0 = time.time()
        if kind == "pretrained" or kind.startswith("shuffle_"):
            if "pre" not in cache:
                cache["pre"] = layer_features(build_model("pretrained", args.null, args.model), enc)
            feats = cache["pre"]
        else:
            model = build_model(kind, args.null, args.model)
            feats = layer_features(model, enc)
            del model
        if args.null == "blocks" and kind.startswith("random_"):  # embeddings kept -> layer 0 must be identical
            if "pre" not in cache:
                cache["pre"] = layer_features(build_model("pretrained", args.null, args.model), enc)
            assert np.allclose(feats[0], cache["pre"][0], atol=1e-5), f"{kind}: layer 0 differs from pretrained"
        y = np.random.default_rng(int(kind.split("_")[1])).permutation(labels) if kind.startswith("shuffle_") else labels
        accs = probe_accuracies(feats, y, folds, args.scaler, args.C)
        with out.open("a") as fh:
            fh.write(json.dumps({"model": kind, "acc": accs}) + "\n")
        print(f"[{i + 1}/{len(todo)}] {kind}: best layer acc {max(accs):.3f} ({time.time() - t0:.0f}s)", flush=True)
    report(out)


def blocks_path(args: argparse.Namespace, n: int | None = None) -> Path:
    n = n or args.n_texts
    return Path(default_out("blocks", args.model, args.unit, n, args.max_len, args.scaler, args.C, args.seed, args.split))


def null_path(args: argparse.Namespace) -> Path:
    """Blocks-null file that supplies test A; --null-n lets a larger-n gain run reuse the n=1000 null."""
    return blocks_path(args, args.null_n)


def run_gain(args: argparse.Namespace) -> None:
    """Test B (baselined gain over layer 0) plus Hewitt et al. 2021 conditional probing
    ([L0; L] vs L0), both paired over the same texts and folds. Per-text correctness is saved."""
    texts, labels = load_texts(args.n_texts, args.seed, args.unit, args.split)
    folds = make_folds(labels)
    feats = layer_features(build_model("pretrained", "blocks", args.model), tokenize(texts, args.max_len, args.model))
    correct = probe_correct(feats, labels, folds, args.scaler, args.C)
    concat = np.stack([np.concatenate([feats[0], f], axis=1) for f in feats[1:]])
    cond = np.vstack([correct[:1], probe_correct(concat, labels, folds, args.scaler, args.C)])  # row 0 = L0 alone
    np.savez_compressed(Path(args.out).with_suffix(".npz"), correct=correct, cond=cond, labels=labels)  # save first
    if not args.null_n or args.null_n == args.n_texts:  # same texts: must match the stored accuracies
        rows = [json.loads(line) for line in blocks_path(args).read_text().splitlines() if line]
        stored = next(r["acc"] for r in rows if r["model"] == "pretrained")
        assert np.allclose(correct.mean(1), stored, atol=1e-9), "per-text correctness != stored accuracy"
    disc = {"l_only": (correct & ~correct[0]).sum(1).tolist(), "l0_only": (~correct & correct[0]).sum(1).tolist()}
    Path(args.out).write_text(json.dumps({"model": args.model, "acc": correct.mean(1).tolist(), **gain_test(correct),
                                          "discordant": disc, "cond": gain_test(cond)}) + "\n")
    report_gain(Path(args.out), null_path(args))


def report_gain(gain_path: Path, blocks_path: Path) -> None:
    g = json.loads(gain_path.read_text())
    rows = [json.loads(line) for line in blocks_path.read_text().splitlines() if line]
    obs = np.array(next(r["acc"] for r in rows if r["model"] == "pretrained"))
    null = np.array([r["acc"] for r in rows if r["model"].startswith("random_")])
    p_a = max_t(obs, null)  # primary (frozen); BH printed for comparison
    p_a_bh = bh_adjust(np.array([mc_p_value(obs[l], null[:, l]) for l in range(len(obs))]))
    p_b = np.r_[1.0, bh_adjust(np.array(g["p"][1:]))]  # BH over layers 1..12; layer 0 is the reference
    has = "discordant" in g  # older files lack the Phase 0d columns
    print(f"\n{g['model']}: A = blocks null (B={len(null)}, max-T), B = gain over layer 0 (paired bootstrap, BH), "
          f"margin {EQUIV_MARGIN}")
    print(f"{'layer':>5} {'acc':>6} {'gain':>7} {'95% CI':>17} {'+L/+L0':>8} {'cond':>7} {'p_A':>7} {'p_A_BH':>7} {'p_B':>7}  verdict")
    for l in range(len(obs)):
        ci = f"[{g['ci_lo'][l]:+.3f}, {g['ci_hi'][l]:+.3f}]"
        disc = f"{g['discordant']['l_only'][l]}/{g['discordant']['l0_only'][l]}" if has else "-"
        cond = f"{g['cond']['gain'][l]:+.3f}" if has else "-"
        if l == 0:
            verdict = "reference (embeddings)"
        else:
            verdict = verdict_for(p_a[l], p_b[l], g.get("ci90_hi", g["ci_hi"])[l], 1 / (len(null) + 1)) if has else "(rerun --gain)"
        print(f"{l:>5} {g['acc'][l]:>6.3f} {g['gain'][l]:>+7.3f} {ci:>17} {disc:>8} {cond:>7} {p_a[l]:>7.4f} "
              f"{p_a_bh[l]:>7.4f} {p_b[l]:>7.4f}  {verdict}")


def report(path: Path) -> None:
    rows = [json.loads(line) for line in path.read_text().splitlines() if line]
    obs = np.array(next(r["acc"] for r in rows if r["model"] == "pretrained"))
    ckpts = [r for r in rows if r["model"].startswith("ckpt_")]
    if ckpts:  # a training curve, not exchangeable null draws: no p-values
        print(f"\n{'model':>14} " + " ".join(f"{'L' + str(l):>5}" for l in range(len(obs))))
        for r in ckpts + [r for r in rows if r["model"] == "pretrained"]:
            print(f"{r['model']:>14} " + " ".join(f"{a:>5.3f}" for a in r["acc"]))
        return
    null = np.array([r["acc"] for r in rows if r["model"].startswith(("random_", "shuffle_"))])
    if len(null) == 0:  # pretrained-only file: nothing to test against yet
        print("\nno null models; pretrained accuracy per layer:")
        print("  ".join(f"L{l}={a:.3f}" for l, a in enumerate(obs)))
        return
    p = np.array([mc_p_value(obs[l], null[:, l]) for l in range(len(obs))])
    p_bh = bh_adjust(p)
    p_floor = 1 / (len(null) + 1)
    print(f"\nnull models: {len(null)}   (smallest possible p = {p_floor:.4f})")
    print(f"{'layer':>5} {'pretrained':>10} {'null mean':>9} {'null sd':>7} {'z':>6} {'p':>7} {'p_BH':>7}  verdict")
    for l in range(len(obs)):
        mu, sd = null[:, l].mean(), null[:, l].std(ddof=1)
        z = (obs[l] - mu) / sd if sd > 1e-9 else float("nan")  # nan: null identical to pretrained
        if p_floor >= 0.05:
            verdict = "underpowered (too few nulls)"
        elif p_bh[l] < 0.05:
            verdict = "beats null"
        else:
            verdict = "not distinguishable (dead salmon)"
        print(f"{l:>5} {obs[l]:>10.3f} {mu:>9.3f} {sd:>7.3f} {z:>6.1f} {p[l]:>7.4f} {p_bh[l]:>7.4f}  {verdict}")



# ---------- Phase 0g: probes learn once on the design reviews, every model is graded on the same fresh reviews ----------
DESIGN_N = 1000          # IMDb train, seed 0, positions 0..499 per class: where C and the layer-0 gate were set
TEST_TOUCHED = 5000      # IMDb test positions 0..4999 per class were used by Phase 0d/0e
Z_POWER = 2.64 + 0.84    # one-sided alpha 0.05/12 (Bonferroni, conservative for BH) + 80% power


def verdict_g(p_a: float, p_above: float, p_below: float, p_floor: float = 0.0) -> str:
    """Phase 0g rule: the margin on both sides, so the verdict does not drift with n.
    Rule 3: if too few nulls to ever pass test A, the layer is UNDERPOWERED, never a dead salmon."""
    if p_floor >= 0.05:
        return "UNDERPOWERED"
    if p_a >= 0.05:
        return "DEAD SALMON"
    if p_above < 0.05:
        return "ADDS"
    if p_below < 0.05:
        return "NO MEANINGFUL GAIN"
    return "UNDETERMINED"


def fit_grade(feats_d: np.ndarray, y_d: np.ndarray, feats_e: np.ndarray, y_e: np.ndarray, scaler: bool, C: float) -> np.ndarray:
    """Per-text correctness (layers, n_eval): one probe per layer fit on the design features, graded on eval."""
    steps = [StandardScaler()] if scaler else []
    probe = make_pipeline(*steps, LogisticRegression(C=C, max_iter=2000))
    return np.array([probe.fit(d, y_d).predict(e) == y_e for d, e in zip(feats_d, feats_e)])


def power_n(disc: float, gain: float, margin: float = EQUIV_MARGIN) -> float:
    """Eval reviews needed to call a layer ADDS (gain > margin) or NO MEANINGFUL GAIN (gain < margin) with 80% power.
    Per-text gain is in {-1, 0, 1}: variance = discordant rate - gain^2."""
    return float("inf") if abs(gain - margin) < 1e-9 else Z_POWER**2 * (disc - gain**2) / (gain - margin) ** 2


def holdout_out(args: argparse.Namespace) -> Path:
    scale = "scale" if args.scaler else "noscale"
    return Path(f"studies/phase0/results/holdout/phase0g_holdout_{args.model.split('/')[-1]}_{args.unit}_{args.split}_o{args.offset}_n{args.n_texts}"
                f"_len{args.max_len}_{scale}_C{args.C:g}_s{args.seed}.jsonl")


def holdout_models(args: argparse.Namespace) -> list[str]:
    kinds = ["pretrained"] + [f"random_{s:03d}" for s in range(args.n_null)] + [f"shuffle_{s:03d}" for s in range(args.n_shuffle)]
    return kinds + ([f"ckpt_{s}" for s in CHECKPOINTS[args.model][1]] if args.ckpt and args.model in CHECKPOINTS else [])


def run_holdout(args: argparse.Namespace) -> None:
    out = holdout_out(args)
    texts_d, y_d = load_texts(DESIGN_N, args.seed, args.unit, "train")
    texts_e, y_e = load_texts(args.n_texts, args.seed, args.unit, args.split, args.offset)
    keep = [i for i, t in enumerate(texts_e) if t not in set(texts_d)]  # IMDb repeats some reviews across splits
    if len(keep) < len(texts_e):
        print(f"dropped {len(texts_e) - len(keep)} eval reviews that duplicate design reviews", flush=True)
    texts_e, y_e = [texts_e[i] for i in keep], y_e[keep]
    assert not set(texts_d) & set(texts_e), "design and eval reviews overlap"
    if args.split == "test":
        assert args.offset >= TEST_TOUCHED, f"test positions < {TEST_TOUCHED} per class were already used (Phase 0d/0e)"
    enc_d, enc_e = tokenize(texts_d, args.max_len, args.model), tokenize(texts_e, args.max_len, args.model)
    todo, done, pre = holdout_models(args), done_models(out), None
    for i, kind in enumerate(todo):
        if kind in done:
            continue
        t0 = time.time()
        if pre is None and not kind.startswith("ckpt_"):  # lazily: a resumed run skips the pretrained row
            model = build_model("pretrained", "blocks", args.model)
            pre = (layer_features(model, enc_d), layer_features(model, enc_e))
            del model
        if kind == "pretrained" or kind.startswith("shuffle_"):
            fd, fe = pre
        else:
            model = build_model(kind, "blocks", args.model)
            fd, fe = layer_features(model, enc_d), layer_features(model, enc_e)
            del model
        if kind.startswith("random_"):  # embeddings kept -> layer 0 must be identical
            assert pre is not None and np.allclose(fd[0], pre[0][0], atol=1e-5) and np.allclose(fe[0], pre[1][0], atol=1e-5), kind
        y = np.random.default_rng(int(kind.split("_")[1])).permutation(y_d) if kind.startswith("shuffle_") else y_d
        correct = fit_grade(fd, y, fe, y_e, args.scaler, args.C)
        if kind == "pretrained":
            np.savez_compressed(out.with_suffix(".npz"), correct=correct, labels=y_e)
        with out.open("a") as fh:
            fh.write(json.dumps({"model": kind, "acc": correct.mean(1).tolist()}) + "\n")
        print(f"[{i + 1}/{len(todo)}] {kind}: best layer acc {correct.mean(1).max():.3f} ({time.time() - t0:.0f}s)", flush=True)
    if not args.no_report:  # official batched run: no peeking at interim verdicts
        report_holdout(out)


def report_holdout(path: Path) -> None:
    rows = [json.loads(line) for line in path.read_text().splitlines() if line]
    acc = {r["model"]: np.array(r["acc"]) for r in rows}
    obs, n = acc["pretrained"], len(np.load(path.with_suffix(".npz"))["labels"])
    correct = np.load(path.with_suffix(".npz"))["correct"]
    null = np.array([a for k, a in acc.items() if k.startswith("random_")])
    shuf = np.array([a for k, a in acc.items() if k.startswith("shuffle_")])
    g = gain_test(correct)
    p_a = max_t(obs, null) if len(null) > 1 else np.ones(len(obs))
    p_above, p_below = (np.r_[1.0, bh_adjust(np.array(g[k][1:]))] for k in ("p_above", "p_below"))
    disc = (correct != correct[0]).mean(1)
    print(f"\n{path.name}: eval n={n}; A = {len(null)} random-layer models (max-T, floor {1 / (len(null) + 1):.4f}); "
          f"B = gain over L0 vs margin {EQUIV_MARGIN} (bootstrap, BH)")
    print(f"{'layer':>5} {'acc':>6} {'gain':>7} {'95% CI':>17} {'p_A':>7} {'p>m':>7} {'p<m':>7} {'disc':>5} {'N@80%':>7}  verdict")
    for l in range(len(obs)):
        v = "reference (embeddings)" if l == 0 else verdict_g(p_a[l], p_above[l], p_below[l], 1 / (len(null) + 1))
        need = "-" if l == 0 else f"{power_n(disc[l], g['gain'][l]):.0f}"
        print(f"{l:>5} {obs[l]:>6.3f} {g['gain'][l]:>+7.3f} [{g['ci_lo'][l]:+.3f}, {g['ci_hi'][l]:+.3f}] {p_a[l]:>7.4f} "
              f"{p_above[l]:>7.4f} {p_below[l]:>7.4f} {disc[l]:>5.3f} {need:>7}  {v}")
    if len(shuf):
        ok = (shuf < obs).all() and abs(shuf.mean() - 0.5) <= 0.02
        print(f"label shuffle ({len(shuf)}): mean {shuf.mean():.3f}, max {shuf.max():.3f}, pretrained beats all at every layer: "
              f"{(shuf < obs).all()} -> {'PASS' if ok else 'FAIL'}")
    ck = sorted((k for k in acc if k.startswith("ckpt_")), key=lambda k: float(k[5:].rstrip("k")))
    if ck:
        half = 1.96 * np.sqrt(0.25 / n)  # widest 95% binomial half-width at this n
        print(f"checkpoint curve (best layer, 95% CI half-width <= {half:.3f}):")
        for k in ck + ["pretrained"]:
            print(f"  {k:>12}: best L{int(acc[k].argmax())} {acc[k].max():.3f}")


def selftest() -> None:
    null = np.array([0.5, 0.6, 0.7])
    assert mc_p_value(0.9, null) == 1 / 4  # beats every null -> smallest p
    assert mc_p_value(0.0, null) == 1.0  # beaten by every null
    # hand-computed: sorted p*n/rank = .04, .06, .0533, .5 -> running min from the top
    adj = bh_adjust(np.array([0.01, 0.04, 0.03, 0.5]))
    assert np.allclose(adj, [0.04, 0.05333, 0.05333, 0.5], atol=1e-4), adj
    review = "Wow.<br /><br />This film was a total waste of time! I loved the music though. Mr. X"
    picks = {review_to_sentence(review, random.Random(s)) for s in range(50)}
    assert picks == {"This film was a total waste of time!", "I loved the music though."}, picks
    assert review_to_sentence("Bad. Ok.", random.Random(0)) == "Bad."  # none long enough -> longest
    # gain_test planted checks: a layer vs itself never "adds"; a strictly better layer does
    rng = np.random.default_rng(1)
    base = rng.random(400) < 0.7
    better = base | (rng.random(400) < 0.3)  # correct wherever base is, plus extra texts
    g = gain_test(np.array([base, base, better]), n_boot=2000)
    assert g["p"][0] == 1.0 and g["p"][1] == 1.0, g["p"]
    assert g["p"][2] < 0.01 and g["gain"][2] > 0, g
    # max-T: a lone clearly-real layer reaches the floor (BH at m=13, B=100 cannot); null layers don't
    rng = np.random.default_rng(2)
    null = rng.normal(0.8, 0.01, size=(100, 13))
    null[:, 0] = 0.8  # identical layer, as layer 0 under the blocks null
    obs = null.mean(0).copy()
    obs[7] += 0.08
    p = max_t(obs, null)
    assert p[7] == 1 / 101 and p[0] == 1.0 and (np.delete(p, [0, 7]) > 0.05).all(), p
    # verdict rule
    assert verdict_for(0.2, 0.001, 0.0) == "DEAD SALMON"
    assert verdict_for(0.01, 0.001, 0.05) == "ADDS"
    assert verdict_for(0.01, 0.5, 0.015) == "NO MEANINGFUL GAIN"
    assert verdict_for(0.01, 0.5, 0.03) == "UNDETERMINED"
    assert verdict_for(0.2, 0.001, 0.0, 1 / 20) == "UNDERPOWERED" and verdict_g(0.2, 0.01, 0.9, 1 / 20) == "UNDERPOWERED"
    const = np.full((100, 2), 0.5)  # constant nulls: beaten -> floor; equalled -> 1
    assert list(max_t(np.array([0.95, 0.5]), const)) == [1 / 101, 1.0]
    odd = np.full((100, 2), 0.5); odd[:, 0] = np.random.default_rng(3).normal(0.5, 0.01, 100); odd[0, 1] = 0.51
    assert max_t(np.array([0.9, 0.5]), odd)[0] == 1 / 101  # one odd null among equal ones does not lift p
    assert verdict_g(0.2, 0.01, 0.9, 1 / 11) == "UNDERPOWERED" and verdict_g(0.2, 0.01, 0.9, 1 / 101) == "DEAD SALMON"
    assert verdict_g(0.2, 0.01, 0.9) == "DEAD SALMON" and verdict_g(0.01, 0.01, 0.9) == "ADDS"
    assert verdict_g(0.01, 0.6, 0.01) == "NO MEANINGFUL GAIN" and verdict_g(0.01, 0.3, 0.3) == "UNDETERMINED"
    half = np.r_[np.ones(2000, bool), np.zeros(2000, bool)]  # planted: ref 50% right; +50 pts; +0; +1 pt (inside margin)
    plus1 = half.copy(); plus1[2000:2040] = True
    gm = gain_test(np.vstack([half, np.ones(4000, bool), half, plus1]), n_boot=2000)
    assert gm["p_above"][1] < 0.01 and gm["p_below"][1] > 0.99      # big gain -> ADDS
    assert gm["p_below"][2] < 0.01 and gm["p_above"][2] > 0.99      # no gain -> NO MEANINGFUL GAIN
    assert gm["p_below"][3] < 0.05 and gm["p_above"][3] > 0.5 and gm["p"][3] < 0.01  # +1 pt: old rule ADDS, new rule not
    x = np.random.default_rng(0).normal(size=(2, 400, 3)); yy = (x[0, :, 0] > 0).astype(int)
    assert fit_grade(x, yy, x, yy, True, 1.0)[0].mean() > 0.95 and fit_grade(x, yy, x, yy, True, 1.0)[1].mean() < 0.65
    assert power_n(0.11, 0.0) > 1000 and power_n(0.11, 0.06) < power_n(0.11, 0.04) and power_n(0.1, 0.02) == float("inf")
    print("selftest ok")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-null", type=int, default=100)
    ap.add_argument("--no-report", action="store_true", help="holdout: skip the verdict table (batched official run)")
    ap.add_argument("--n-texts", type=int, default=1000)
    ap.add_argument("--max-len", type=int, default=128)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--model", default="bert-base-uncased",
                    help="bert-base-uncased, roberta-base, gpt2, EleutherAI/pythia-160m")
    ap.add_argument("--null", choices=["full", "blocks", "shuffle", "checkpoint"], default="blocks")
    ap.add_argument("--unit", choices=["review", "sentence"], default="review")
    ap.add_argument("--split", choices=["train", "test"], default="train",
                    help="IMDb split; test = untouched texts for confirmatory runs")
    ap.add_argument("--scaler", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--C", type=float, default=1.0)
    ap.add_argument("--pretrained-only", action="store_true",
                    help="probe the pretrained model only; writes to the same file a null run resumes")
    ap.add_argument("--out", help="default: one file per config, so resumed runs never mix configs")
    ap.add_argument("--report-only", action="store_true")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--gain", action="store_true", help="Phase 0c test B: does each layer add beyond layer 0?")
    ap.add_argument("--holdout", action="store_true", help="Phase 0g: probes learn on the design reviews, graded on fresh ones")
    ap.add_argument("--offset", type=int, default=0, help="--holdout: first review position per class of the eval set")
    ap.add_argument("--n-shuffle", type=int, default=100, help="--holdout: label-shuffle probes")
    ap.add_argument("--ckpt", action="store_true", help="--holdout: also grade early training checkpoints (BERT, Pythia)")
    ap.add_argument("--null-n", type=int, help="--gain: n_texts of the blocks-null file used for test A (default: --n-texts)")
    a = ap.parse_args()
    a.out = a.out or default_out(a.null, a.model, a.unit, a.n_texts, a.max_len, a.scaler, a.C, a.seed, a.split)
    if a.gain:
        a.out = str(blocks_path(a)).replace("/blocks/phase0_blocks_", "/gain/phase0c_gain_")
    if a.selftest:
        selftest()
    elif a.holdout and a.report_only:
        report_holdout(holdout_out(a))
    elif a.holdout:
        run_holdout(a)
    elif a.gain and a.report_only:
        report_gain(Path(a.out), null_path(a))
    elif a.gain:
        run_gain(a)
    elif a.report_only:
        report(Path(a.out))
    else:
        run(a)
