"""IMDB movie reviews (Maas et al., 2011): 25,000 training and 25,000 test reviews,
half positive, half negative. Downloaded from the Hugging Face Hub (stanfordnlp/imdb)."""

import re

import numpy as np

TAG = re.compile(r"<[^>]+>")


def clean(text: str) -> str:
    """The raw reviews contain HTML line breaks (<br />)."""
    return re.sub(r"\s+", " ", TAG.sub(" ", text)).strip()


def load_imdb(val_size: int = 2500, seed: int = 0):
    """Returns (train_texts, train_labels), (val...), (test...). Validation is cut from the
    official training set and used to tune settings; the test set is only used at the end."""
    from datasets import load_dataset
    ds = load_dataset("stanfordnlp/imdb")
    tr_x = np.array([clean(t) for t in ds["train"]["text"]], dtype=object)
    tr_y = np.array(ds["train"]["label"])
    te_x = np.array([clean(t) for t in ds["test"]["text"]], dtype=object)
    te_y = np.array(ds["test"]["label"])
    order = np.random.default_rng(seed).permutation(len(tr_x))
    va, tr = order[:val_size], order[val_size:]
    return (tr_x[tr], tr_y[tr]), (tr_x[va], tr_y[va]), (te_x, te_y)


def balanced_subset(y: np.ndarray, n: int, seed: int = 0) -> np.ndarray:
    """Indices of n examples, half of each class (for the learning curve)."""
    rng = np.random.default_rng(seed)
    idx = [rng.choice(np.flatnonzero(y == c), n // 2, replace=False) for c in (0, 1)]
    return rng.permutation(np.concatenate(idx))


def length_bucket(n_words: int) -> str:
    for lim, name in [(150, "< 150 words"), (300, "150-300"), (500, "300-500")]:
        if n_words < lim:
            return name
    return "500+ words"


# Hand-written probes (not from the dataset): negation, contrast and sarcasm-like cases.
PROBES = [
    ("Not bad at all, I actually enjoyed it.", 1),
    ("I expected to hate this film, but I loved every minute.", 1),
    ("The actors are famous and the budget was huge, yet it is boring from start to finish.", 0),
    ("Brilliant cast, beautiful music, and a story that goes absolutely nowhere.", 0),
    ("Not a single good scene in two hours.", 0),
    ("I wouldn't call it a masterpiece, but it's a solid, fun watch.", 1),
    ("Oh great, another two hours of my life I will never get back.", 0),
    ("It's not perfect, but I'd happily watch it again.", 1),
    ("Everyone says this is the best movie of the year. They are wrong.", 0),
    ("The first half drags, but the ending is so good it makes up for everything.", 1),
    ("Terrible.", 0),
    ("Wonderful.", 1),
]


def head_tail_ids(ids, max_len=256):
    """Keep the first and last tokens of a long text instead of only the first.
    `ids` excludes [CLS]/[SEP]; two slots are left for them."""
    room = max_len - 2
    if len(ids) <= room:
        return list(ids)
    head = room // 2
    return list(ids[:head]) + list(ids[len(ids) - (room - head):])
