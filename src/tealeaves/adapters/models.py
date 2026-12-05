"""One model's view of the texts: per-layer features, pooled over real tokens only.
Weights load in the dtype the model's config names (transformers' default): Pythia runs in fp16, as Phase 0 did."""

from __future__ import annotations

from enum import StrEnum
from functools import cache

import numpy as np
import torch
from pydantic import Field, validate_call
from transformers import AutoConfig, AutoModel, AutoTokenizer, BatchEncoding

from tealeaves.adapters.revisions import Commit, Revisions
from tealeaves.core.contracts import FrozenModel


class Forward(StrEnum):
    """How texts go through the model. Only `padded` equals Phase 0 bit for bit: cutting a batch to its longest text
    changes the float sums, so in the bucketed modes a text's features depend on which texts share its batch."""

    PADDED = "padded"
    BUCKETED = "bucketed"
    BUCKETED_FP16 = "bucketed_fp16"

    @property
    def cut(self) -> bool:
        """Sort texts by real length and cut each batch to its longest: ~1.8x faster at 512 tokens."""
        return self is not Forward.PADDED

    @property
    def half(self) -> bool:
        """fp16 autocast on the GPU: ~1.8x more; nothing for a model already loaded in fp16 (Pythia)."""
        return self is Forward.BUCKETED_FP16


class ModelAdapter(FrozenModel):
    name: str
    max_len: int = Field(gt=0)
    batch: int = Field(default=32, gt=0)
    forward: Forward = Forward.PADDED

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
        tok.padding_side = "right"  # a bucketed batch is cut at its longest text: only trailing pads may be dropped
        enc = tok(texts, padding=True, truncation=True, max_length=self.max_len, return_tensors="pt",
                  return_special_tokens_mask=True)
        real = enc["attention_mask"] * (1 - enc.pop("special_tokens_mask"))
        empty = (real.sum(1) == 0).nonzero().flatten().tolist()
        if empty:  # pooled over padding (0/0) or BERT's [CLS]/[SEP] alone: a feature of no text
            raise ValueError(f"texts {empty[:10]} have no tokens for {self.name}")
        return enc

    @torch.no_grad()
    def features(self, model: torch.nn.Module, enc: BatchEncoding) -> np.ndarray:
        """Mask-aware mean-pooled hidden states, (layers, n_texts, hidden), in the texts' order; pooled in fp32."""
        device = self.device()
        if self.forward.half and device == "cpu":  # checked where it runs: a GPU run's config still loads on a laptop
            raise ValueError(f"forward {self.forward} needs a GPU; on the CPU use {Forward.BUCKETED}")  # 8x slower there
        mask = enc["attention_mask"].cpu()
        lengths = mask.sum(1)
        if self.forward.cut and not torch.equal(mask, (torch.arange(mask.shape[1]) < lengths[:, None]).to(mask.dtype)):
            raise ValueError(f"forward {self.forward} cuts each batch after its longest text: it needs right-padded "
                             "encodings, as tokenize makes")
        model = model.to(device).eval()
        # stable: texts tied at max_len keep their order, so the same call always builds the same batches
        order = torch.argsort(lengths, descending=True, stable=True) if self.forward.cut else torch.arange(len(lengths))
        chunks = []
        for i in range(0, len(order), self.batch):
            rows = order[i : i + self.batch]
            width = int(lengths[rows].max()) if self.forward.cut else enc["input_ids"].shape[1]
            part = {k: v[rows, :width].to(device) for k, v in enc.items()}
            mask = part["attention_mask"].unsqueeze(-1).float()
            with torch.autocast(device, dtype=torch.float16, enabled=self.forward.half):
                hidden = model(**part, output_hidden_states=True).hidden_states
            chunks.append(torch.stack([(h.float() * mask).sum(1) / mask.sum(1) for h in hidden]).cpu().numpy())
        features = np.concatenate(chunks, axis=1)
        features[:, order.numpy()] = features.copy()  # back to the texts' order
        return features
