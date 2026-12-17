"""Follow-up experiment: DistilBERT loses to TF-IDF on long reviews, where it only sees the
first 256 tokens. Retrain it identically (all 22,500 reviews, 2 epochs, same seed) but keep the
first 127 and last 127 tokens of each review. Reviews often end with the verdict.

Compares against results/test_predictions.npz from src.run (run that first) and writes
results/head_tail.json.  Usage:  python -m src.head_tail
"""

import json
from math import erf, sqrt
from pathlib import Path

import numpy as np
import torch

from src import bert
from src.data import length_bucket, load_imdb

ROOT = Path(__file__).resolve().parent.parent
BUCKETS = ["< 150 words", "150-300", "300-500", "500+ words"]


def mcnemar(a_right, b_right):
    """Two-sided McNemar test (normal approximation, continuity-corrected) on paired predictions."""
    b = int((a_right & ~b_right).sum())
    c = int((~a_right & b_right).sum())
    z = (abs(b - c) - 1) / sqrt(max(1, b + c))
    return {"only_first_right": b, "only_second_right": c, "p_value": float(1 - erf(z / sqrt(2)))}


def main():
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    (xtr, ytr), _, (xte, yte) = load_imdb()
    tok, model, sec = bert.train(xtr, ytr, dev, epochs=2, strategy="head_tail",
                                 log=lambda r: print("head_tail", r, flush=True))
    ht = (bert.predict_proba(tok, model, xte, dev, strategy="head_tail") > 0.5).astype(int)

    prev = np.load(ROOT / "results" / "test_predictions.npz")
    assert (prev["y"] == yte).all()
    head, tfidf = prev["distilbert"], prev["tfidf"]
    words = np.array([len(t.split()) for t in xte])
    by_len = {}
    for name in BUCKETS:
        m = np.array([length_bucket(w) == name for w in words])
        by_len[name] = {"n": int(m.sum()), "tfidf": round(float((tfidf[m] == yte[m]).mean()), 4),
                        "distilbert_head": round(float((head[m] == yte[m]).mean()), 4),
                        "distilbert_head_tail": round(float((ht[m] == yte[m]).mean()), 4)}
    out = {"train_sec": round(sec, 1),
           "test_acc": {"tfidf": round(float((tfidf == yte).mean()), 4),
                        "distilbert_head": round(float((head == yte).mean()), 4),
                        "distilbert_head_tail": round(float((ht == yte).mean()), 4)},
           "accuracy_by_length": by_len,
           "mcnemar_head_vs_head_tail": mcnemar(head == yte, ht == yte),
           "mcnemar_tfidf_vs_head_tail": mcnemar(tfidf == yte, ht == yte),
           "mcnemar_tfidf_vs_head": mcnemar(tfidf == yte, head == yte)}
    (ROOT / "results" / "head_tail.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2), flush=True)


if __name__ == "__main__":
    main()
