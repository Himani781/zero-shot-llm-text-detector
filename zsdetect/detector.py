"""Wraps one or two Hugging Face causal LMs and computes all zero-shot scores for a batch of texts."""
from __future__ import annotations

import torch

from .scores import SINGLE_MODEL_SCORES, binoculars, fast_detectgpt


class ZeroShotDetector:
    """
    observer:  scoring model p (also the only model needed for single-model scores).
    performer: optional second model q that shares the tokenizer. Enables Binoculars and
               two-model Fast-DetectGPT (q samples, p scores), the stronger configurations.
    """

    def __init__(self, observer, tokenizer=None, performer=None, device=None, max_tokens: int = 512):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.observer = observer.eval().to(self.device)
        self.performer = performer.eval().to(self.device) if performer is not None else None
        self.tokenizer = tokenizer
        self.max_tokens = max_tokens
        if self.performer is not None:
            vo, vp = self.observer.config.vocab_size, self.performer.config.vocab_size
            if vo != vp:
                raise ValueError(f"observer/performer vocab mismatch ({vo} vs {vp}); they must share a tokenizer")

    @classmethod
    def from_pretrained(cls, observer: str = "gpt2", performer: str | None = None, **kw):
        from transformers import AutoModelForCausalLM, AutoTokenizer

        dtype = torch.float16 if torch.cuda.is_available() else torch.float32
        tok = AutoTokenizer.from_pretrained(observer)
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        obs = AutoModelForCausalLM.from_pretrained(observer, torch_dtype=dtype)
        perf = AutoModelForCausalLM.from_pretrained(performer, torch_dtype=dtype) if performer else None
        return cls(obs, tok, perf, **kw)

    def tokenize(self, texts: list[str]):
        enc = self.tokenizer(texts, return_tensors="pt", padding=True, truncation=True,
                             max_length=self.max_tokens)
        return enc["input_ids"], enc["attention_mask"]

    @torch.no_grad()
    def score_ids(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> dict[str, torch.Tensor]:
        input_ids = input_ids.to(self.device)
        attention_mask = attention_mask.to(self.device)
        # Shift: logits at position t-1 predict token t.
        targets, mask = input_ids[:, 1:], attention_mask[:, 1:].float()
        obs = self.observer(input_ids=input_ids, attention_mask=attention_mask).logits[:, :-1]
        out = {name: fn(obs, targets, mask) for name, fn in SINGLE_MODEL_SCORES.items()}
        if self.performer is not None:
            perf = self.performer(input_ids=input_ids, attention_mask=attention_mask).logits[:, :-1]
            out["fast_detectgpt_2model"] = fast_detectgpt(obs, targets, mask, ref_logits=perf)
            out["binoculars"] = binoculars(obs, perf, targets, mask)
        return {k: v.float().cpu() for k, v in out.items()}

    def score_texts(self, texts: list[str], batch_size: int = 8) -> dict[str, list[float]]:
        if self.tokenizer is None:
            raise ValueError("a tokenizer is required to score raw text")
        results: dict[str, list[float]] = {}
        for i in range(0, len(texts), batch_size):
            ids, mask = self.tokenize(texts[i:i + batch_size])
            for k, v in self.score_ids(ids, mask).items():
                results.setdefault(k, []).extend(v.tolist())
        return results
