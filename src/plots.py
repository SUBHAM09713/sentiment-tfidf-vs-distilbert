import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def make_all(root):
    m = json.loads((root / "results" / "metrics.json").read_text())
    a = root / "assets"; a.mkdir(exist_ok=True)
    c = m["learning_curve"]
    n = [r["train_size"] for r in c]
    fig, ax = plt.subplots(figsize=(6.5, 3.8), dpi=120)
    ax.plot(n, [100 * r["tfidf_test_acc"] for r in c], "o-", label="TF-IDF + logistic regression")
    ax.plot(n, [100 * r["distilbert_test_acc"] for r in c], "o-", label="DistilBERT (fine-tuned)")
    for r in c:
        ax.annotate(f"{100 * r['tfidf_test_acc']:.1f}", (r["train_size"], 100 * r["tfidf_test_acc"]), xytext=(4, -12), textcoords="offset points", fontsize=8)
        ax.annotate(f"{100 * r['distilbert_test_acc']:.1f}", (r["train_size"], 100 * r["distilbert_test_acc"]), xytext=(4, 5), textcoords="offset points", fontsize=8)
    ax.set(xscale="log", xlabel="training reviews (log scale)", ylabel="test accuracy (%)",
           title="Accuracy on 25,000 test reviews vs. training data")
    ax.set_xticks(n); ax.set_xticklabels([f"{x:,}" for x in n])
    ax.grid(alpha=.3); ax.legend(frameon=False); fig.tight_layout(); fig.savefig(a / "learning_curve.png"); plt.close(fig)

    b = m["accuracy_by_length"]
    names = list(b)
    series = [("TF-IDF", [b[k]["tfidf"] for k in names]),
              ("DistilBERT, first 256 tokens", [b[k]["distilbert"] for k in names])]
    ht = root / "results" / "head_tail.json"
    if ht.exists():   # follow-up experiment (src/head_tail.py)
        h = json.loads(ht.read_text())["accuracy_by_length"]
        series.append(("DistilBERT, first 127 + last 127 tokens", [h[k]["distilbert_head_tail"] for k in names]))
    fig, ax = plt.subplots(figsize=(6.8, 3.6), dpi=120)
    w = 0.8 / len(series)
    for s_i, (label, vals) in enumerate(series):
        ax.bar([i - 0.4 + w * (s_i + 0.5) for i in range(len(names))], [100 * v for v in vals], w, label=label)
    ax.set_xticks(list(range(len(names)))); ax.set_xticklabels([f"{k}\n(n={b[k]['n']:,})" for k in names], fontsize=8)
    lo = min(min(v) for _, v in series) * 100
    ax.set(ylim=(lo - 3, 100), ylabel="test accuracy (%)", title="Accuracy by review length")
    ax.legend(frameon=False, fontsize=8, loc="upper right"); ax.grid(axis="y", alpha=.3)
    fig.tight_layout(); fig.savefig(a / "accuracy_by_length.png"); plt.close(fig)
