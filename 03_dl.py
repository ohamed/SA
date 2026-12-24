"""Deep learning models (BiLSTM, CNN-BiLSTM) with pre-trained Arabic FastText embeddings (PyTorch).

Fixes relative to the submitted paper: packed (masked) sequences so padding does not drown the
signal, gradient clipping, up to 20 epochs with early stopping (as the paper states), class-balanced batches by
stratified splits, and constant-prediction detection in the saved metrics (pred_pos_share).

Usage:
  python 03_dl.py --dataset AJGT --models LSTM CNN-LSTM
"""
import argparse
import gzip
import sys
import urllib.request
from collections import Counter

import numpy as np
import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence

sys.path.insert(0, ".")
from config import CACHE_DIR, DL, MAIN_TEXT  # noqa: E402
from src.common import Timer, load_dataset, log_environment, metrics, run_neural_protocol  # noqa: E402

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
PAD, UNK = 0, 1


# ------------------------------------------------------------ embeddings ----

def fasttext_vectors(words, ds):
    """Return {word: vector} for the dataset vocabulary, caching a small .npz per dataset."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache = CACHE_DIR / f"fasttext_{ds}.npz"
    if cache.exists():
        z = np.load(cache, allow_pickle=True)
        return dict(zip(z["words"], z["vecs"]))
    gz = CACHE_DIR / "cc.ar.300.vec.gz"
    if not gz.exists():
        print("downloading FastText Arabic vectors (~1.3 GB, once)...", flush=True)
        urllib.request.urlretrieve(DL["fasttext_url"], gz)
    wanted, found = set(words), {}
    with gzip.open(gz, "rt", encoding="utf-8", errors="ignore") as f:
        next(f)
        for line in f:
            w, rest = line.split(" ", 1)
            if w in wanted:
                found[w] = np.asarray(rest.split(), dtype=np.float32)
    np.savez(cache, words=np.array(list(found)), vecs=np.stack(list(found.values())))
    print(f"FastText coverage: {len(found)}/{len(wanted)} word types", flush=True)
    return found


# ---------------------------------------------------------------- models ----

class BiLSTM(nn.Module):
    def __init__(self, emb, hidden, dropout, conv=False):
        super().__init__()
        self.emb = nn.Embedding.from_pretrained(torch.tensor(emb), freeze=False, padding_idx=PAD)
        self.conv = nn.Conv1d(emb.shape[1], 128, kernel_size=3, padding=1) if conv else None
        self.lstm = nn.LSTM(128 if conv else emb.shape[1], hidden, batch_first=True, bidirectional=True)
        self.drop = nn.Dropout(dropout)
        self.out = nn.Linear(4 * hidden, 2)

    def forward(self, x, lengths):
        h = self.emb(x)
        if self.conv is not None:
            h = torch.relu(self.conv(h.transpose(1, 2))).transpose(1, 2)
        packed = pack_padded_sequence(h, lengths.cpu(), batch_first=True, enforce_sorted=False)
        out, _ = self.lstm(packed)
        out, _ = nn.utils.rnn.pad_packed_sequence(out, batch_first=True, total_length=x.shape[1])
        mask = (x != PAD).unsqueeze(-1).float()
        mean = (out * mask).sum(1) / mask.sum(1).clamp(min=1)
        mx = out.masked_fill(mask == 0, -1e9).max(1).values
        return self.out(self.drop(torch.cat([mean, mx], dim=1)))


# ------------------------------------------------------------- training -----

def encode(texts, vocab):
    seqs = [[vocab.get(w, UNK) for w in t.split()][:DL["max_len"]] or [UNK] for t in texts]
    lens = torch.tensor([len(s) for s in seqs])
    x = torch.zeros(len(seqs), max(lens), dtype=torch.long)
    for i, s in enumerate(seqs):
        x[i, :len(s)] = torch.tensor(s)
    return x, lens


def predict(model, x, lens):
    model.eval()
    probs = []
    with torch.no_grad():
        for i in range(0, len(x), 256):
            logits = model(x[i:i + 256].to(DEVICE), lens[i:i + 256])
            probs.append(torch.softmax(logits, -1)[:, 1].cpu())
    p = torch.cat(probs).numpy()
    return (p >= 0.5).astype(int), p


def make_run_fn(df, ds, text_col, conv):
    all_words = {w for t in df[text_col] for w in t.split()}
    vectors = fasttext_vectors(all_words, ds)

    def run_fn(cfg, split, seed):
        tr, va, te = (df.loc[split[k]] for k in ("train", "val", "test"))
        counts = Counter(w for t in tr[text_col] for w in t.split())
        vocab = {w: i + 2 for i, w in enumerate(sorted(counts))}
        rng = np.random.default_rng(seed)
        emb = rng.normal(0, 0.1, (len(vocab) + 2, 300)).astype(np.float32)
        emb[PAD] = 0
        hits = 0
        for w, i in vocab.items():
            if w in vectors:
                emb[i] = vectors[w]
                hits += 1
        Xtr, Ltr = encode(tr[text_col], vocab)
        Xva, Lva = encode(va[text_col], vocab)
        Xte, Lte = encode(te[text_col], vocab)
        ytr = torch.tensor(tr["label"].to_numpy())

        model = BiLSTM(emb, cfg["hidden"], DL["dropout"], conv=conv).to(DEVICE)
        opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"])
        loss_fn = nn.CrossEntropyLoss()
        g = torch.Generator().manual_seed(seed)
        best_f1, best_state, best_epoch, bad = -1, None, 0, 0
        with Timer() as t:
            for epoch in range(1, DL["max_epochs"] + 1):
                model.train()
                perm = torch.randperm(len(Xtr), generator=g)
                for i in range(0, len(perm), DL["batch_size"]):
                    b = perm[i:i + DL["batch_size"]]
                    opt.zero_grad()
                    loss = loss_fn(model(Xtr[b].to(DEVICE), Ltr[b]), ytr[b].to(DEVICE))
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    opt.step()
                f1 = metrics(va["label"].to_numpy(), predict(model, Xva, Lva)[0])["f1_macro"]
                if f1 > best_f1:
                    best_f1, best_epoch, bad = f1, epoch, 0
                    best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
                else:
                    bad += 1
                    if bad >= DL["patience"]:
                        break
        model.load_state_dict(best_state)
        y_pred, score = predict(model, Xte, Lte)
        meta = {"text_column": text_col, "best_epoch": best_epoch, "epochs_run": epoch,
                "val_f1": best_f1, "train_seconds": t.seconds, "peak_gpu_mb": t.peak_gpu_mb,
                "vocab_size": len(vocab), "fasttext_coverage": hits / max(len(vocab), 1),
                "trainable_params": sum(p.numel() for p in model.parameters() if p.requires_grad),
                "device": DEVICE}
        return {"val_f1": best_f1, "test_ids": te["ID"].to_numpy(), "y_true": te["label"].to_numpy(),
                "y_pred": y_pred, "score": score, "meta": meta}
    return run_fn


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="AJGT")
    ap.add_argument("--models", nargs="+", default=["LSTM", "CNN-LSTM"])
    ap.add_argument("--tune_from", default=None)
    ap.add_argument("--seeds", nargs="+", type=int, default=None)
    a = ap.parse_args()
    log_environment()
    df = load_dataset(a.dataset)
    for m in a.models:
        run_fn = make_run_fn(df, a.dataset, MAIN_TEXT["dl"], conv=(m == "CNN-LSTM"))
        run_neural_protocol(a.dataset, m, "main", DL["grid"], run_fn, seeds=a.seeds, tune_from=a.tune_from)


if __name__ == "__main__":
    main()
