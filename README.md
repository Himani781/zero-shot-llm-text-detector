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

## Architecture

```mermaid
flowchart LR
    TX["Input text"] --> TOK["Shared tokenizer<br/>x₁ … x_T (≤ 512 tokens)"]

    subgraph OBS["Observer / scoring model p (e.g. base LLM)"]
        O1["Causal LM forward pass"] --> O2["Next-token log-probs<br/>log p(· | x₁…x_(t−1))  ∈ ℝ^(T×V)"]
    end
    subgraph PERF["Performer / sampling model q (optional, e.g. instruct LLM)"]
        P1["Causal LM forward pass"] --> P2["Next-token probs<br/>q(· | x₁…x_(t−1))  ∈ ℝ^(T×V)"]
    end

    TOK --> O1
    TOK --> P1

    O2 --> LL["log-likelihood<br/>mean log p(x_t)"]
    O2 --> LR["log-rank<br/>−mean log rank(x_t)"]
    O2 --> EN["entropy<br/>−mean H(p_t)"]
    O2 --> FD1["Fast-DetectGPT (1 model)<br/>analytic μ_t, σ²_t under p"]
    O2 --> FD2["Fast-DetectGPT (2 models)<br/>μ_t, σ²_t under q"]
    P2 --> FD2
    O2 --> BI["Binoculars<br/>log PPL_p / X-PPL_(q,p)"]
    P2 --> BI

    LL --> OUT["Score table<br/>higher = more likely machine"]
    LR --> OUT
    EN --> OUT
    FD1 --> OUT
    FD2 --> OUT
    BI --> OUT
    OUT --> EVAL["zsdetect eval<br/>AUROC · TPR@1%FPR"]
```

Everything is computed from **one forward pass per model**. Fast-DetectGPT's expectations are summed exactly over the vocabulary instead of sampled, so there is no perturbation model (the original DetectGPT needed about 100 T5 rewrites per text).

### How the Fast-DetectGPT statistic is formed at each position

```mermaid
flowchart TB
    A["Position t: context x₁…x_(t−1)"] --> B["Scoring distribution log p(v | x₁…x_(t−1))<br/>over all V tokens"]
    A --> C["Sampling distribution q(v | x₁…x_(t−1))"]
    B --> D["Observed: log p(x_t)"]
    B --> E["Expected: μ_t = Σ_v q(v) log p(v)"]
    C --> E
    B --> F["Variance: σ²_t = Σ_v q(v) (log p(v))² − μ_t²"]
    C --> F
    D --> G["Sum over t"]
    E --> G
    F --> G
    G --> H["d(x) = (Σ log p(x_t) − Σ μ_t) / √Σ σ²_t<br/>human ≈ 0 · machine ≫ 0"]
```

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

### Controlled synthetic benchmark (reproducible)

`python experiments/synthetic_benchmark.py` runs offline on CPU in about a minute. A small randomly initialised GPT-2 plays the role of "the language". **Human-like** text is sampled from it at temperature 1.0, so it is typical under the model, which is the assumption zero-shot detectors make about human writing. **Machine** text comes from the same model under the decoding strategies real LLM products use. A closely related second model serves as performer.

AUROC / TPR at 1% FPR:

| Machine decoding | log-likelihood | log-rank | entropy | Fast-DetectGPT | Fast-DetectGPT (2 models) | Binoculars |
|---|---|---|---|---|---|---|
| temperature 0.8 | 0.990 / 0.80 | 0.994 / 0.88 | 0.555 / 0.05 | **0.999 / 0.98** | 0.996 / 0.93 | **0.999 / 0.98** |
| top-p 0.9 | 0.938 / 0.50 | 0.954 / 0.57 | 0.776 / 0.26 | 0.956 / 0.59 | 0.936 / 0.32 | **0.959 / 0.64** |
| greedy | 0.998 / 0.96 | 1.000 / 1.00 | 0.334 / 0.07 | 1.000 / 1.00 | 0.998 / 0.97 | 1.000 / 1.00 |

200 human + 200 machine sequences of 64 tokens, vocabulary 512, seed 0.

**What this shows:**
- The normalised statistics (Fast-DetectGPT and Binoculars) beat raw log-likelihood. The gap is largest at the strict 1% FPR operating point, which AUROC alone hides.
- **Nucleus (top-p) sampling is the hardest case**: it only trims the tail of the distribution, so the text stays close to typical. TPR at 1% FPR falls to about 0.6 even for the best methods.
- **Raw entropy is unreliable** (AUROC below 0.5 for greedy): greedy decoding follows the argmax path, which can run through high-entropy contexts. This matches the literature's finding that entropy alone is a weak detector.

> These are **synthetic sanity-check results** in an idealised setting where "human" text comes from the scoring model itself. They are not real-world accuracy.

### Real-dataset benchmarks (in progress)

| Dataset (generator) | log-lik | log-rank | entropy | Fast-DetectGPT | Binoculars |
|---|---|---|---|---|---|
| XSum (GPT-2-XL) | | | | | |
| WritingPrompts (Llama-3-8B) | | | | | |
| RAID subset | | | | | |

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
