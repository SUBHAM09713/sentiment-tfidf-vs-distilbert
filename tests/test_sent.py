import numpy as np

from src.data import PROBES, balanced_subset, clean, length_bucket
from src.tfidf import make_model, top_words, tune_and_fit


def test_clean_removes_html_breaks():
    assert clean("Great film.<br /><br />Loved it!  ") == "Great film. Loved it!"


def test_balanced_subset():
    y = np.array([0] * 100 + [1] * 50)
    idx = balanced_subset(y, 40)
    assert len(idx) == 40 and len(set(idx)) == 40 and (y[idx] == 1).sum() == 20


def test_length_buckets():
    assert [length_bucket(n) for n in (10, 150, 450, 900)] == ["< 150 words", "150-300", "300-500", "500+ words"]


def test_probes_are_balanced():
    assert len(PROBES) == 12 and sum(y for _, y in PROBES) == 6


def test_tfidf_learns_and_exposes_words():
    pos = ["a wonderful brilliant film", "loved it, wonderful acting", "brilliant and moving", "great fun, loved the cast"] * 10
    neg = ["a terrible boring film", "hated it, awful acting", "boring and dull", "awful mess, terrible cast"] * 10
    x = np.array(pos + neg, dtype=object); y = np.array([1] * 40 + [0] * 40)
    m, C, _, scores = tune_and_fit(x, y, x, y, Cs=(1, 4))
    assert (m.predict(np.array(["wonderful", "terrible"], dtype=object)) == [1, 0]).all()
    w = top_words(m, k=3)
    assert set(w["positive"]) & {"wonderful", "brilliant", "loved"} and set(w["negative"]) & {"terrible", "boring", "awful"}


def test_head_tail_keeps_both_ends():
    from src.data import head_tail_ids
    assert head_tail_ids(list(range(10)), max_len=256) == list(range(10))
    ids = list(range(1000))
    kept = head_tail_ids(ids, max_len=256)
    assert len(kept) == 254
    assert kept[:127] == list(range(127)) and kept[-127:] == list(range(873, 1000))
