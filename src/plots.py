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
    fig, ax = plt.subplots(figsize=(6.5, 3.4), dpi=120)
    x = range(len(names))
    ax.bar([i - 0.2 for i in x], [100 * b[k]["tfidf"] for k in names], 0.4, label="TF-IDF")
    ax.bar([i + 0.2 for i in x], [100 * b[k]["distilbert"] for k in names], 0.4, label="DistilBERT")
    ax.set_xticks(list(x)); ax.set_xticklabels([f"{k}\n(n={b[k]['n']:,})" for k in names], fontsize=8)
    lo = min(min(b[k]["tfidf"], b[k]["distilbert"]) for k in names) * 100
    ax.set(ylim=(lo - 3, 100), ylabel="test accuracy (%)", title="Accuracy by review length")
    ax.legend(frameon=False); ax.grid(axis="y", alpha=.3); fig.tight_layout(); fig.savefig(a / "accuracy_by_length.png"); plt.close(fig)
