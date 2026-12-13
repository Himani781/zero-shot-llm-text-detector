r"""Zero-shot statistics for detecting LLM-generated text.

All functions take the next-token logits of a causal language model and the observed token ids.
Shapes: logits (B, T, V) already aligned so that logits[:, t] predicts ids[:, t]; ids (B, T);
mask (B, T) with 1 for real tokens. Every score is returned per sequence (B,).

Direction convention: for every score here, a HIGHER value means MORE LIKELY MACHINE-GENERATED.
(Binoculars is reported as its negative so that this holds everywhere.)
"""
from __future__ import annotations

import torch
import torch.nn.functional as F


def _masked_mean(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    return (x * mask).sum(-1) / mask.sum(-1).clamp(min=1)


def log_likelihood(logits, ids, mask):
    """Mean log p(x_t | x_<t). LLM text sits in high-likelihood regions of the model."""
    lp = F.log_softmax(logits.float(), -1).gather(-1, ids.unsqueeze(-1)).squeeze(-1)
    return _masked_mean(lp, mask)


def log_rank(logits, ids, mask):
    """Negative mean log-rank of the observed token (rank 1 = model's top choice).
    Gehrmann et al., GLTR (2019); Mitchell et al. (2023)."""
    observed = logits.gather(-1, ids.unsqueeze(-1))
    rank = (logits > observed).sum(-1).float() + 1.0
    return -_masked_mean(torch.log(rank), mask)


def entropy(logits, ids, mask):
    """Negative mean predictive entropy: machine text tends to follow low-entropy paths."""
    lp = F.log_softmax(logits.float(), -1)
    h = -(lp.exp() * lp).sum(-1)
    return -_masked_mean(h, mask)


def fast_detectgpt(score_logits, ids, mask, ref_logits=None):
    r"""Analytic Fast-DetectGPT conditional probability curvature (Bao et al., ICLR 2024).

    With scoring model p and sampling (reference) model q, for every position t

        \mu_t      = E_{\tilde x \sim q}[\log p(\tilde x)]
        \sigma^2_t = Var_{\tilde x \sim q}[\log p(\tilde x)]

    and the sequence score is the standardised gap

        d(x) = (\sum_t \log p(x_t) - \sum_t \mu_t) / \sqrt{\sum_t \sigma^2_t}.

    Human text has typical log-probabilities (d ~ 0); LLM text sits above its own expectation (d >> 0).
    No perturbation model or sampling is needed: the expectation is computed exactly over the vocabulary.
    """
    ref_logits = score_logits if ref_logits is None else ref_logits
    lp = F.log_softmax(score_logits.float(), -1)
    q = F.softmax(ref_logits.float(), -1)
    ll = lp.gather(-1, ids.unsqueeze(-1)).squeeze(-1)
    mu = (q * lp).sum(-1)
    var = (q * lp.pow(2)).sum(-1) - mu.pow(2)
    num = ((ll - mu) * mask).sum(-1)
    den = (var * mask).sum(-1).clamp(min=1e-8).sqrt()
    return num / den


def binoculars(observer_logits, performer_logits, ids, mask):
    r"""Binoculars score (Hans et al., ICML 2024), returned NEGATED so higher = machine.

        B(x) = log PPL_{M1}(x) / log X-PPL_{M1,M2}(x)

    log PPL is the observer's mean surprise on the text; the cross-perplexity is the mean
    cross-entropy between the performer's and the observer's next-token distributions. Dividing
    by it normalises away how "surprising the prompt is" in general, which is what fools plain
    perplexity detectors.
    """
    lp_obs = F.log_softmax(observer_logits.float(), -1)
    p_perf = F.softmax(performer_logits.float(), -1)
    log_ppl = _masked_mean(-lp_obs.gather(-1, ids.unsqueeze(-1)).squeeze(-1), mask)
    x_ent = _masked_mean(-(p_perf * lp_obs).sum(-1), mask)
    return -(log_ppl / x_ent.clamp(min=1e-8))


SINGLE_MODEL_SCORES = {
    "log_likelihood": log_likelihood,
    "log_rank": log_rank,
    "entropy": entropy,
    "fast_detectgpt": lambda lg, ids, m: fast_detectgpt(lg, ids, m),
}
