# Zero-Shot LLM Text Detector

A small, well-tested implementation of the main **zero-shot** methods for detecting text written by large language models. Zero-shot means no detector is trained: each method uses only the probabilities a language model assigns to the text. This is useful when new LLMs appear faster than labelled training data.

| Score | Needs | Idea |
|---|---|---|
| `log_likelihood` | 1 LM | LLM text sits in high-probability regions |
| `log_rank` | 1 LM | LLM tokens are usually near the top of the model's ranking ([GLTR](https://arxiv.org/abs/1906.04043)) |
| `entropy` | 1 LM | LLM text follows low-entropy continuations |
| `fast_detectgpt` | 1 LM | Analytic conditional probability curvature ([Bao et al., ICLR 2024](https://arxiv.org/abs/2310.05130)) |
| `fast_detectgpt_2model` | 2 LMs | Sampling model *q* ≠ scoring model *p* |
| `binoculars` | 2 LMs | Perplexity normalised by cross-perplexity ([Hans et al., ICML 2024](https://arxiv.org/abs/2401.12070)) |

**Convention:** for every score, a higher value means more likely machine-generated.

## The probabilistic idea

For a text $x = (x_1,\dots,x_T)$, a scoring model $p$ and a sampling model $q$, Fast-DetectGPT compares the observed log-likelihood with what the model expects at each position:

$$
\mu_t = \mathbb{E}_{\tilde x\sim q(\cdot\mid x_{<t})}\big[\log p(\tilde x\mid x_{<t})\big],\qquad
\sigma_t^2 = \operatorname{Var}_{\tilde x\sim q}\big[\log p(\tilde x\mid x_{<t})\big]
$$

$$
d(x) = \frac{\sum_t \log p(x_t\mid x_{<t}) - \sum_t \mu_t}{\sqrt{\sum_t \sigma_t^2}}
$$

Both moments are computed **exactly over the vocabulary**, with no perturbation model and no sampling. That makes it about 340× faster than the original DetectGPT. When $q = p$, $d(x)$ is a z-score: text sampled from the model has $d \approx 0$ with unit variance (checked in `tests/test_scores.py`). LLM text, usually decoded with low temperature or nucleus sampling, sits well above zero.

Binoculars divides the observer's log-perplexity by the cross-entropy between performer and observer:

$$
B(x) = \frac{-\frac1T\sum_t \log p_1(x_t\mid x_{<t})}{-\frac1T\sum_t \sum_{v} p_2(v\mid x_{<t})\,\log p_1(v\mid x_{<t})}
$$

This cancels out how inherently surprising the topic or prompt is, which is what fools plain perplexity thresholds.

## Install and use

```bash
pip install -e ".[dev]"

# data.jsonl: {"text": "...", "label": 0|1}   (1 = machine)
zsdetect score data.jsonl --out scores.csv --observer gpt2 --performer gpt2-medium
zsdetect eval scores.csv      # AUROC and TPR at 1% FPR for every method
```

For stronger results, use a modern pair that shares a tokenizer, such as `--observer Qwen/Qwen2.5-1.5B --performer Qwen/Qwen2.5-1.5B-Instruct`. The *base* model is the observer and the *instruct* model the performer, as in the Binoculars paper.

From Python:

```python
from zsdetect.detector import ZeroShotDetector
det = ZeroShotDetector.from_pretrained("gpt2", "gpt2-medium")
det.score_texts(["Some paragraph to check ..."])
```

## Why TPR at 1% FPR

In forensic and academic-integrity settings, a false accusation of AI use is costly. AUROC hides behaviour at the strict thresholds that matter in practice, so `eval` also reports the detection rate when only 1% of human texts are flagged.

## Suggested benchmarks

- The XSum / SQuAD / WritingPrompts splits used by DetectGPT and Fast-DetectGPT
- [RAID](https://arxiv.org/abs/2405.07940), a robustness benchmark with adversarial attacks and many generators
- [M4](https://arxiv.org/abs/2305.14902), multilingual and multi-domain (useful for Norwegian and other languages)

## Results

| Dataset | log-lik | log-rank | entropy | Fast-DetectGPT | Binoculars |
|---|---|---|---|---|---|
| _to be filled_ | | | | | |

## Tests

```bash
pytest -q
```

The tests run offline on CPU in seconds with a tiny random GPT-2. They check that every score ranks the model's own generations above random token sequences, that Fast-DetectGPT is a calibrated z-score under the model, and that padding is handled correctly.

## Roadmap

- [ ] Robustness study: paraphrasing attacks (DIPPER), homoglyphs, translation round-trips
- [ ] Sentence-level scores for mixed human/AI documents
- [ ] Watermark detection (Kirchenbauer et al., 2023) alongside the zero-shot scores

## License

MIT
