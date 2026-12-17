"""Run every experiment and write results/ and assets/.

1. Learning curve: both models trained on 500, 2,000 and all 22,500 training reviews,
   scored on the full 25,000-review test set.
2. Speed and size: training time, prediction time per 1,000 reviews, model size.
3. Error analysis on the full-data models: agreement, accuracy by review length, probes.

Usage:  python -m src.run   (then python -m src.head_tail for the truncation follow-up)
"""

import json
import pickle
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

from src import bert
from src.data import PROBES, balanced_subset, length_bucket, load_imdb
from src.tfidf import top_words, tune_and_fit

ROOT = Path(__file__).resolve().parent.parent
SIZES = [500, 2000, None]                     # None = all training reviews
BERT_EPOCHS = {500: 4, 2000: 3, None: 2}      # fewer examples -> more passes over them


def acc(p, y):
    return round(float((p == y).mean()), 4)


def main():
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    (xtr, ytr), (xva, yva), (xte, yte) = load_imdb()
    print(f"train {len(xtr)}, val {len(xva)}, test {len(xte)}, device {dev}", flush=True)
    curve, final = [], {}
    for n in SIZES:
        idx = np.arange(len(xtr)) if n is None else balanced_subset(ytr, n)
        label = len(idx)
        tf, C, tf_sec, _ = tune_and_fit(xtr[idx], ytr[idx], xva, yva)
        tf_pred = tf.predict(xte)
        tok, bm, b_sec = bert.train(xtr[idx], ytr[idx], dev, epochs=BERT_EPOCHS[n],
                                    log=lambda r, n=label: print("bert", n, r, flush=True))
        b_prob = bert.predict_proba(tok, bm, xte, dev)
        b_pred = (b_prob > 0.5).astype(int)
        row = {"train_size": label, "tfidf_test_acc": acc(tf_pred, yte), "tfidf_C": C,
               "tfidf_train_sec": round(tf_sec, 1), "distilbert_test_acc": acc(b_pred, yte),
               "distilbert_epochs": BERT_EPOCHS[n], "distilbert_train_sec": round(b_sec, 1)}
        curve.append(row); print(row, flush=True)
        if n is None:
            final = {"tf": tf, "tf_pred": tf_pred, "tok": tok, "bert": bm, "b_pred": b_pred, "b_prob": b_prob}
        else:
            del bm; torch.cuda.empty_cache()

    tf, tok, bm = final["tf"], final["tok"], final["bert"]
    tp, bp = final["tf_pred"], final["b_pred"]

    # speed: 1,000 test reviews; TF-IDF on CPU; DistilBERT on GPU and on CPU (200 reviews, scaled)
    sample = xte[np.random.default_rng(1).choice(len(xte), 1000, replace=False)]
    t = time.time(); tf.predict(sample); tf_ms = (time.time() - t)
    t = time.time(); bert.predict_proba(tok, bm, sample, dev); b_gpu = (time.time() - t)
    bm_cpu = bm.to("cpu")
    t = time.time(); bert.predict_proba(tok, bm_cpu, sample[:200], "cpu", bs=32); b_cpu = (time.time() - t) * 5
    bm = bm_cpu.to(dev)
    with tempfile.TemporaryDirectory() as d:
        pickle.dump(tf, open(Path(d) / "tf.pkl", "wb")); tf_mb = (Path(d) / "tf.pkl").stat().st_size / 1e6
    b_mb = sum(p.numel() for p in bm.parameters()) * 4 / 1e6
    speed = {"tfidf_sec_per_1000_cpu": round(tf_ms, 2), "distilbert_sec_per_1000_gpu": round(b_gpu, 2),
             "distilbert_sec_per_1000_cpu": round(b_cpu, 1), "tfidf_model_mb": round(tf_mb, 1),
             "distilbert_model_mb_fp32": round(b_mb, 1),
             "distilbert_params": int(sum(p.numel() for p in bm.parameters()))}

    # errors
    agree = {"both_right": int(((tp == yte) & (bp == yte)).sum()), "only_tfidf_right": int(((tp == yte) & (bp != yte)).sum()),
             "only_distilbert_right": int(((tp != yte) & (bp == yte)).sum()), "both_wrong": int(((tp != yte) & (bp != yte)).sum())}
    words = np.array([len(t.split()) for t in xte])
    buckets = {}
    for name in ["< 150 words", "150-300", "300-500", "500+ words"]:
        m = np.array([length_bucket(w) == name for w in words])
        buckets[name] = {"n": int(m.sum()), "tfidf": acc(tp[m], yte[m]), "distilbert": acc(bp[m], yte[m])}
    # the test set is sorted by label, so measure on a random sample, not the first rows
    sample_idx = np.random.default_rng(0).choice(len(xte), 5000, replace=False)
    tok_lens = np.array([len(tok(t, truncation=False)["input_ids"]) for t in xte[sample_idx]])
    truncated_share = round(float((tok_lens > 256).mean()), 3)
    probe_x = np.array([p[0] for p in PROBES], dtype=object); probe_y = np.array([p[1] for p in PROBES])
    probes = [{"text": t, "label": int(y), "tfidf": int(a), "distilbert": int(b)}
              for t, y, a, b in zip(probe_x, probe_y, tf.predict(probe_x), (bert.predict_proba(tok, bm, probe_x, dev) > 0.5).astype(int))]

    out = {"device": dev, "learning_curve": curve, "speed_and_size": speed, "agreement_on_test": agree,
           "accuracy_by_length": buckets, "share_of_reviews_over_256_tokens": truncated_share,
           "probes": probes, "probe_accuracy": {"tfidf": round(np.mean([p["tfidf"] == p["label"] for p in probes]), 3),
                                                "distilbert": round(np.mean([p["distilbert"] == p["label"] for p in probes]), 3)},
           "tfidf_top_words": top_words(tf)}
    res = ROOT / "results"; res.mkdir(exist_ok=True)
    (res / "metrics.json").write_text(json.dumps(out, indent=2))
    np.savez_compressed(res / "test_predictions.npz", y=yte, tfidf=tp, distilbert=bp, distilbert_prob=final["b_prob"].astype(np.float32))
    from src.plots import make_all
    make_all(ROOT)
    print(json.dumps(out, indent=2), flush=True)


if __name__ == "__main__":
    main()
