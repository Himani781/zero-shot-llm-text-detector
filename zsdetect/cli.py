"""Score a JSONL file of texts and evaluate every detector.

Input: one JSON object per line, {"text": "...", "label": 0 or 1} (1 = machine). Label is optional
for `score`.

    zsdetect score data.jsonl --out scores.csv [--observer gpt2] [--performer gpt2-medium]
    zsdetect eval  scores.csv
"""
from __future__ import annotations

import argparse
import csv
import json

import numpy as np


def _read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def cmd_score(args):
    from .detector import ZeroShotDetector

    rows = _read_jsonl(args.data)
    det = ZeroShotDetector.from_pretrained(args.observer, args.performer, max_tokens=args.max_tokens)
    scores = det.score_texts([r["text"] for r in rows], batch_size=args.batch_size)
    with open(args.out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["idx", "label", *scores])
        for i, r in enumerate(rows):
            w.writerow([i, r.get("label", ""), *(f"{scores[k][i]:.6f}" for k in scores)])
    print(f"wrote {len(rows)} rows -> {args.out}")


def evaluate_csv(path) -> dict:
    from sklearn.metrics import roc_auc_score

    with open(path, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    y = np.array([int(r["label"]) for r in rows])
    names = [k for k in rows[0] if k not in ("idx", "label")]
    report = {}
    for k in names:
        s = np.array([float(r[k]) for r in rows])
        auc = roc_auc_score(y, s)
        # TPR at 1% FPR: what matters when false accusations are costly.
        thr = np.quantile(s[y == 0], 0.99)
        report[k] = {"auroc": round(float(auc), 4),
                     "tpr@1%fpr": round(float((s[y == 1] > thr).mean()), 4)}
    return report


def main(argv=None):
    ap = argparse.ArgumentParser(prog="zsdetect", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("score")
    p.add_argument("data"); p.add_argument("--out", required=True)
    p.add_argument("--observer", default="gpt2"); p.add_argument("--performer")
    p.add_argument("--batch-size", type=int, default=8); p.add_argument("--max-tokens", type=int, default=512)
    p = sub.add_parser("eval"); p.add_argument("scores")
    args = ap.parse_args(argv)
    if args.cmd == "score":
        cmd_score(args)
    else:
        print(json.dumps(evaluate_csv(args.scores), indent=2))


if __name__ == "__main__":
    main()
