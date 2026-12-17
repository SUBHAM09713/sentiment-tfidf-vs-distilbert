# Sentiment analysis: TF-IDF vs DistilBERT, measured properly

![tests](https://github.com/SUBHAM09713/sentiment-tfidf-vs-distilbert/actions/workflows/tests.yml/badge.svg)

Is a fine-tuned transformer worth it over a 10 MB linear model? I trained both on IMDB movie
reviews, scored them on all 25,000 test reviews, and measured more than accuracy:

- how much training data each needs
- speed and size
- where each one fails
- whether the transformer's weak spot can be fixed

**Short answer:** DistilBERT wins, but by less than you'd expect (91.4% vs 90.3%). It loses to
TF-IDF on long reviews because it only reads the first 256 tokens. Reading the first 127 *and last*
127 tokens instead fixes most of that and lifts it to **93.1%**.

## Setup

- **Data:** [IMDB reviews](https://huggingface.co/datasets/stanfordnlp/imdb) (Maas et al., 2011):
  25,000 training and 25,000 test reviews, half positive. 2,500 training reviews are held out as
  validation for tuning. The test set is used only for the final scores.
- **Baseline:** TF-IDF on words and word pairs + logistic regression. C is tuned on validation.
- **Transformer:** `distilbert-base-uncased` (67M parameters), fine-tuned in plain PyTorch.
  Settings: max 256 tokens, batch 16, learning rate 3e-5 with warm-up and linear decay, mixed
  precision, on a laptop RTX 3050 (4 GB).

## 1. How much data does each need?

![learning curve](assets/learning_curve.png)

| training reviews | TF-IDF | DistilBERT | gap |
|---|---|---|---|
| 500 | 82.0% | 86.2% | +4.2 |
| 2,000 | 86.3% | 88.6% | +2.4 |
| 22,500 (all) | 90.3% | 91.4% | +1.1 |

The transformer's head start comes from pre-training, so it matters most when labelled data is
scarce. With 500 reviews it is 4 points ahead. With 22,500, the simple model has nearly caught up.

## 2. What does the extra point cost?

| | TF-IDF | DistilBERT | ratio |
|---|---|---|---|
| training time (all data) | 16 s, CPU | 511 s, GPU | 31× |
| predict 1,000 reviews, CPU | 1.5 s | 118 s | **79×** |
| predict 1,000 reviews, GPU | – | 2.7 s | |
| model size | 9.6 MB | 268 MB | 28× |

Without a GPU, DistilBERT is about 80 times slower to serve. For a high-volume, low-stakes
filter that can matter more than one point of accuracy.

## 3. Where each one fails

The two models make different mistakes. On the 25,000 test reviews, TF-IDF gets 1,154 right that
DistilBERT gets wrong, and DistilBERT gets 1,428 right that TF-IDF gets wrong. Only 991 fool both.
DistilBERT's edge is real: McNemar's test gives p ≈ 8×10⁻⁸.

**Review length is the biggest pattern:**

![accuracy by review length](assets/accuracy_by_length.png)

On reviews under 300 words, DistilBERT is 2–3 points ahead. On longer ones it falls *behind* TF-IDF,
to 84% on 500+ words. The cause is truncation: **41% of test reviews are longer than 256 tokens**,
and DistilBERT never sees the rest. TF-IDF counts every word, however long the review.

## 4. Fixing it: keep the ending too

Reviewers often save the verdict for the last lines ("...overall, a waste of two hours"). So I
retrained DistilBERT exactly as before (same data, epochs, seed and 256-token budget). This time
it got the **first 127 and last 127 tokens** of each review (`src/head_tail.py`).

| | overall | 300–500 words | 500+ words |
|---|---|---|---|
| TF-IDF | 90.3% | 89.5% | **90.2%** |
| DistilBERT, first 256 tokens | 91.4% | 86.0% | 83.9% |
| **DistilBERT, first 127 + last 127** | **93.1%** | **91.6%** | 89.6% |

- Accuracy goes up 1.65 points overall for the same cost: same model, same input length, same speed.
- The long-review collapse is mostly gone. On 300–500 words it goes from 86.0% to 91.6%. On 500+
  words it goes from 83.9% to 89.6%, still just below TF-IDF.
- The new version gets 990 reviews right that the old one missed, and misses 577 that the old
  one got. McNemar's z = 10.4, p < 10⁻¹⁰.
- Caveat: one training run each. Short reviews (< 150 words) are rarely truncated, yet they also
  moved, by +0.4 points. That is a rough size for run-to-run noise. The +5.6-point gains on long
  reviews are far beyond it.

## 5. Hand-written test sentences

Twelve sentences I wrote, aimed at negation, contrast and sarcasm. Both models got 9 of 12, and
they failed on **the same three**:

- *"Brilliant cast, beautiful music, and a story that goes absolutely nowhere."* (negative)
- *"Oh great, another two hours of my life I will never get back."* (sarcasm)
- *"Everyone says this is the best movie of the year. They are wrong."* (negative)

Both handled "Not bad at all, I actually enjoyed it" and "I wouldn't call it a masterpiece, but it's
a solid, fun watch". Twelve sentences prove nothing statistically. Still, they suggest that strong
positive words placed before a short negative twist fool both models.

**What TF-IDF learned** (largest weights): *worst, bad, awful, boring, waste, terrible* on one side,
*great, excellent, perfect, wonderful, amazing, superb* on the other. One odd one: *today* is
strongly positive. It probably comes from phrases like "one of the best films made today", which
makes it a dataset quirk, not sentiment.

## Limitations

- One run per configuration. No seeds were averaged (each full DistilBERT run is ~9 minutes on my GPU).
- IMDB reviews are long and polar. Results on short, mixed-sentiment text (tweets, product reviews)
  may differ.
- For 500 and 2,000 reviews, TF-IDF's best C was 16, the edge of the search grid. A wider grid might
  add a little to the baseline at those sizes.
- DistilBERT uses fixed settings from common practice. They were not tuned on validation, which
  favours the baseline if anything.

## Run it

```bash
pip install -r requirements.txt
python -m src.run          # learning curve, speed, errors (the full fine-tune is ~9 min on an RTX 3050)
python -m src.head_tail    # the truncation follow-up (~10 min; needs src.run's predictions)
pytest -q
```

Results land in `results/metrics.json` and `results/head_tail.json`. Charts go in `assets/`.

```
src/data.py        IMDB loading, cleaning, length buckets, probe sentences, head+tail truncation
src/tfidf.py       TF-IDF + logistic regression, C tuned on validation
src/bert.py        DistilBERT fine-tuning and prediction (plain PyTorch)
src/run.py         main experiments
src/head_tail.py   truncation experiment with McNemar tests
src/plots.py       charts
```
