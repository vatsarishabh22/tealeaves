"""One model's view of the texts: per-layer features, pooled over real tokens only.
Weights load in the dtype the model's config names (transformers' default): Pythia runs in fp16, as Phase 0 did."""

from __future__ import annotations

from functools import cache

import numpy as np
import torch
from pydantic import Field, validate_call
from transformers import AutoConfig, AutoModel, AutoTokenizer, BatchEncoding

from tealeaves.adapters.revisions import Commit, Revisions
from tealeaves.core.contracts import FrozenModel


class ModelAdapter(FrozenModel):
    name: str
    max_len: int = Field(gt=0)
    batch: int = Field(default=32, gt=0)

    @staticmethod
    @cache
    def device() -> str:
        """An NVIDIA GPU (Linux servers), then Apple's GPU, then the CPU."""
        if torch.cuda.is_available():
            return "cuda"
        return "mps" if torch.backends.mps.is_available() else "cpu"

    @staticmethod
    @validate_call
    def load(repo: str, revision: Commit) -> torch.nn.Module:
        """The one loader of published weights, at a commit, on the CPU, in eval mode. Weights a checkpoint lacks
        (roberta-base's pooler) are drawn at random, inside a fork, so loading never moves the caller's random stream."""
        with torch.random.fork_rng(devices=[]), torch.device("cpu"):
            return AutoModel.from_pretrained(repo, revision=revision).eval()

    def trained(self) -> torch.nn.Module:
        """The model the claim is about; every null is compared against it."""
        return self.load(self.name, Revisions.model(self.name))

    def tokenize(self, texts: list[str]) -> BatchEncoding:
        tok = AutoTokenizer.from_pretrained(self.name, revision=Revisions.model(self.name))
        config = AutoConfig.from_pretrained(self.name, revision=Revisions.model(self.name))
        limit = min(tok.model_max_length, config.max_position_embeddings)  # RoBERTa: 512 of 514; Pythia's tokenizer has none
        if self.max_len > limit:  # past the position table the model reads out-of-range embeddings, or crashes
            raise ValueError(f"max_len {self.max_len} exceeds the {limit} positions {self.name} has")
        if tok.pad_token is None:  # GPT-2 / Pythia: pad with EOS; the attention mask drops it from pooling
            tok.pad_token = tok.eos_token
        enc = tok(texts, padding=True, truncation=True, max_length=self.max_len, return_tensors="pt",
                  return_special_tokens_mask=True)
        real = enc["attention_mask"] * (1 - enc.pop("special_tokens_mask"))
        empty = (real.sum(1) == 0).nonzero().flatten().tolist()
        if empty:  # pooled over padding (0/0) or BERT's [CLS]/[SEP] alone: a feature of no text
            raise ValueError(f"texts {empty[:10]} have no tokens for {self.name}")
        return enc

    @torch.no_grad()
    def features(self, model: torch.nn.Module, enc: BatchEncoding) -> np.ndarray:
        """Mask-aware mean-pooled hidden states, (layers, n_texts, hidden)."""
        model = model.to(self.device()).eval()
        chunks = []
        for i in range(0, enc["input_ids"].shape[0], self.batch):
            part = {k: v[i : i + self.batch].to(self.device()) for k, v in enc.items()}
            mask = part["attention_mask"].unsqueeze(-1).float()
            hidden = model(**part, output_hidden_states=True).hidden_states
            chunks.append(torch.stack([(h * mask).sum(1) / mask.sum(1) for h in hidden]).float().cpu().numpy())
        return np.concatenate(chunks, axis=1)
