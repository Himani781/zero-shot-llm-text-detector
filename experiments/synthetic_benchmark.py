"""Controlled synthetic benchmark (runs offline on CPU in about a minute).

Setting: a small randomly initialised GPT-2 plays the role of "the language". Text sampled from it at
temperature 1.0 stands in for HUMAN text: it is typical under the model, which is the property the
zero-shot detectors assume human text has. MACHINE text is produced from the same model with the
decoding strategies real LLM products use: lower temperature, nucleus (top-p) sampling, and greedy.

This is an idealised sanity check of the detectors' statistics, not a claim about real-world accuracy.
See the README for real-dataset benchmarks.

    python experiments/synthetic_benchmark.py            # prints a Markdown table
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from transformers import GPT2Config, GPT2LMHeadModel

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from zsdetect.detector import ZeroShotDetector  # noqa: E402

VOCAB, LENGTH, N, SEED = 512, 64, 200, 0


def build_models():
    torch.manual_seed(SEED)
    cfg = GPT2Config(vocab_size=VOCAB, n_positions=128, n_embd=64, n_layer=2, n_head=2,
                     bos_token_id=0, eos_token_id=0, pad_token_id=0)
    observer = GPT2LMHeadModel(cfg).eval()
    with torch.no_grad():  # give the random model a realistic, peaked next-token distribution
        observer.lm_head.weight.mul_(6.0)
    performer = GPT2LMHeadModel(cfg).eval()
    performer.load_state_dict(observer.state_dict())
    with torch.no_grad():  # a closely related second model, as with base vs. instruct LLMs
        for p in performer.transformer.h[-1].parameters():
            p.add_(0.02 * torch.randn_like(p))
    return observer, performer


@torch.no_grad()
def generate(model, n, **decoding):
    torch.manual_seed(SEED + hash(tuple(sorted(decoding.items()))) % 1000)
    start = torch.randint(0, VOCAB, (n, 1))
    return model.generate(start, max_length=LENGTH, min_length=LENGTH, pad_token_id=0, **decoding)


def tpr_at_fpr(y, s, fpr=0.01):
    thr = np.quantile(s[y == 0], 1 - fpr)
    return float((s[y == 1] > thr).mean())


def main():
    observer, performer = build_models()
    det = ZeroShotDetector(observer, performer=performer, device="cpu")
    human = generate(observer, N, do_sample=True, temperature=1.0, top_k=0)
    settings = {
        "temperature 0.8": dict(do_sample=True, temperature=0.8, top_k=0),
        "top-p 0.9": dict(do_sample=True, top_p=0.9, top_k=0),
        "greedy": dict(do_sample=False),
    }
    mask = torch.ones(N, LENGTH, dtype=torch.long)
    s_h = det.score_ids(human, mask)
    names = list(s_h)
    rows = []
    for label, dec in settings.items():
        s_m = det.score_ids(generate(observer, N, **dec), mask)
        y = np.r_[np.zeros(N), np.ones(N)]
        cells = []
        for k in names:
            s = np.r_[s_h[k].numpy(), s_m[k].numpy()]
            cells.append(f"{roc_auc_score(y, s):.3f} / {tpr_at_fpr(y, s):.2f}")
        rows.append((label, cells))
    print("| Machine decoding | " + " | ".join(names) + " |")
    print("|---|" + "---|" * len(names))
    for label, cells in rows:
        print(f"| {label} | " + " | ".join(cells) + " |")
    print(f"\nAUROC / TPR@1%FPR, {N} human + {N} machine sequences of {LENGTH} tokens, vocab {VOCAB}, seed {SEED}.")


if __name__ == "__main__":
    main()
