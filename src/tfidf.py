"""Baseline: TF-IDF word and word-pair features + logistic regression."""

import time

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline


def make_model(C: float = 4.0, max_features: int = 200_000):
    return make_pipeline(
        TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=max_features, sublinear_tf=True,
                        strip_accents="unicode", lowercase=True),
        LogisticRegression(C=C, max_iter=2000),
    )


def tune_and_fit(x_tr, y_tr, x_va, y_va, Cs=(0.5, 1, 2, 4, 8, 16)):
    """Pick C on the validation set, then refit on train only. Returns model, best C, fit seconds."""
    scores = {}
    for C in Cs:
        m = make_model(C).fit(x_tr, y_tr)
        scores[C] = float((m.predict(x_va) == y_va).mean())
    best = max(scores, key=scores.get)
    t0 = time.time()
    model = make_model(best).fit(x_tr, y_tr)
    return model, best, time.time() - t0, scores


def top_words(model, k=15):
    vec, clf = model.named_steps["tfidfvectorizer"], model.named_steps["logisticregression"]
    names = np.array(vec.get_feature_names_out())
    w = clf.coef_[0]
    order = np.argsort(w)
    return {"negative": names[order[:k]].tolist(), "positive": names[order[-k:][::-1]].tolist()}
