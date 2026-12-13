"""Offline tests with a tiny random GPT-2. Text the model generated itself (greedy, low entropy)
must score as 'more machine' than uniformly random tokens: this is the property every detector relies on."""
import csv

import numpy as np
import pytest
import torch
from transformers import GPT2Config, GPT2LMHeadModel

from zsdetect.cli import evaluate_csv
from zsdetect.detector import ZeroShotDetector
from zsdetect.scores import binoculars, fast_detectgpt

V, T, N = 64, 24, 12


@pytest.fixture(scope="module")
def models():
    torch.manual_seed(0)
    cfg = GPT2Config(vocab_size=V, n_positions=64, n_embd=32, n_layer=2, n_head=2)
    obs = GPT2LMHeadModel(cfg)
    # Sharpen the random model so its own generations are clearly low-entropy.
    with torch.no_grad():
        obs.lm_head.weight.mul_(8.0)
    perf = GPT2LMHeadModel(cfg); perf.load_state_dict(obs.state_dict())
    with torch.no_grad():
        for p in perf.transformer.h[-1].parameters():
            p.add_(0.01 * torch.randn_like(p))
    return obs, perf


def machine_and_random(model):
    torch.manual_seed(1)
    start = torch.randint(0, V, (N, 1))
    machine = model.generate(start, max_length=T, do_sample=False, pad_token_id=0)
    random = torch.randint(0, V, (N, T))
    return machine, random


def test_all_scores_separate_machine_from_random(models):
    obs, perf = models
    det = ZeroShotDetector(obs, performer=perf, device="cpu")
    machine, random = machine_and_random(obs)
    mask = torch.ones(N, T, dtype=torch.long)
    sm, sr = det.score_ids(machine, mask), det.score_ids(random, mask)
    assert set(sm) == {"log_likelihood", "log_rank", "entropy", "fast_detectgpt",
                       "fast_detectgpt_2model", "binoculars"}
    for k in sm:
        assert sm[k].mean() > sr[k].mean(), k


def test_fast_detectgpt_is_zero_mean_under_model():
    """Tokens sampled from p itself give a standardised score of about 0 (it is a z-score)."""
    torch.manual_seed(0)
    logits = torch.randn(2000, 30, 10)
    ids = torch.distributions.Categorical(logits=logits).sample()
    s = fast_detectgpt(logits, ids, torch.ones(2000, 30))
    assert abs(s.mean().item()) < 0.1 and abs(s.std().item() - 1) < 0.1


def test_binoculars_padding_is_ignored():
    torch.manual_seed(0)
    lo, lp = torch.randn(1, 10, 16), torch.randn(1, 10, 16)
    ids = torch.randint(0, 16, (1, 10))
    full = binoculars(lo[:, :6], lp[:, :6], ids[:, :6], torch.ones(1, 6))
    mask = torch.tensor([[1.] * 6 + [0.] * 4])
    assert torch.allclose(full, binoculars(lo, lp, ids, mask), atol=1e-5)


def test_eval_csv(tmp_path):
    rng = np.random.default_rng(0)
    path = tmp_path / "s.csv"
    with open(path, "w", newline="") as f:
        w = csv.writer(f); w.writerow(["idx", "label", "a"])
        for i in range(200):
            y = i % 2
            w.writerow([i, y, rng.normal(loc=2.0 * y)])
    rep = evaluate_csv(path)
    assert rep["a"]["auroc"] > 0.8
