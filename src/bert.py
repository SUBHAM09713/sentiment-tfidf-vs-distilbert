"""Fine-tune DistilBERT (distilbert-base-uncased) for binary sentiment, in plain PyTorch."""

import os
import time

os.environ.setdefault("USE_HUB_KERNELS", "NO")

import numpy as np
import torch
from torch.utils.data import DataLoader

MODEL = "distilbert-base-uncased"


def load(device):
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL, num_labels=2).to(device)
    return tok, model


def batches(tok, texts, labels=None, max_len=256, bs=16, shuffle=False, seed=0):
    idx = np.arange(len(texts))
    if shuffle:
        idx = np.random.default_rng(seed).permutation(idx)
    for i in range(0, len(idx), bs):
        j = idx[i:i + bs]
        enc = tok(list(texts[j]), truncation=True, max_length=max_len, padding=True, return_tensors="pt")
        if labels is not None:
            enc["labels"] = torch.tensor(labels[j])
        yield enc


def train(texts, labels, device, epochs=1, lr=3e-5, bs=16, max_len=256, seed=0, log=print):
    torch.manual_seed(seed)
    tok, model = load(device)
    steps = epochs * ((len(texts) + bs - 1) // bs)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / max(1, int(0.06 * steps))) * max(0.0, (steps - s) / steps))
    scaler = torch.amp.GradScaler(enabled=device == "cuda")
    model.train()
    t0, step = time.time(), 0
    for ep in range(epochs):
        for enc in batches(tok, texts, labels, max_len, bs, shuffle=True, seed=seed + ep):
            enc = {k: v.to(device) for k, v in enc.items()}
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=device == "cuda"):
                loss = model(**enc).loss
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt); scaler.update(); sched.step()
            step += 1
            if step % 200 == 0:
                log({"step": step, "of": steps, "loss": round(loss.item(), 4), "sec": round(time.time() - t0)})
    return tok, model, time.time() - t0


@torch.no_grad()
def predict_proba(tok, model, texts, device, max_len=256, bs=64):
    model.eval()
    out = []
    for enc in batches(tok, texts, None, max_len, bs):
        enc = {k: v.to(device) for k, v in enc.items()}
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=device == "cuda"):
            logits = model(**enc).logits.float()
        out.append(torch.softmax(logits, -1)[:, 1].cpu().numpy())
    return np.concatenate(out)
