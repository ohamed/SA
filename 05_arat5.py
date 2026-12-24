"""Generative text-to-text model (AraT5) fine-tuned to produce the label word.

Prediction is made by comparing the model's likelihood of the two label words ("إيجابي" / "سلبي")
for each tweet (rank classification), so every output is a valid label and precision/recall/F1
are computed in the same way as for the other models. Learning rate chosen from 4 values on
validation; Adafactor; up to 10 epochs with early stopping (patience 2).

Usage:
  python 05_arat5.py --dataset AJGT
"""
import argparse
import sys

import numpy as np
import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
from transformers.optimization import Adafactor

sys.path.insert(0, ".")
from config import ARAT5, MAIN_TEXT  # noqa: E402
from src.common import Timer, load_dataset, log_environment, metrics, run_neural_protocol  # noqa: E402

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def load_tokenizer(model_id):
    """AutoTokenizer, with a fallback for transformers versions whose T5 tokenizer cannot read
    the AraT5v2 vocabulary: the fast tokenizer is then built directly from tokenizer.json."""
    try:
        return AutoTokenizer.from_pretrained(model_id)
    except Exception as e:  # noqa: BLE001
        print(f"AutoTokenizer failed ({type(e).__name__}: {e}); loading tokenizer.json directly", flush=True)
        from huggingface_hub import hf_hub_download
        from tokenizers import Tokenizer
        from transformers import PreTrainedTokenizerFast
        path = hf_hub_download(model_id, "tokenizer.json")
        return PreTrainedTokenizerFast(tokenizer_object=Tokenizer.from_file(path),
                                       pad_token="<pad>", eos_token="</s>", unk_token="<unk>")


def make_run_fn(df, text_col):
    tok = load_tokenizer(ARAT5["model"])
    from transformers import AutoConfig
    cfg_pad = AutoConfig.from_pretrained(ARAT5["model"]).pad_token_id
    print(f"tokenizer pad id {tok.pad_token_id}, model pad id {cfg_pad}, eos id {tok.eos_token_id}", flush=True)
    assert tok.pad_token_id == cfg_pad, "tokenizer and model disagree on the padding token"
    words = [ARAT5["label_words"][0], ARAT5["label_words"][1]]
    lab = tok(text_target=words, padding=True, return_tensors="pt")["input_ids"]
    lab[lab == tok.pad_token_id] = -100
    lab = lab.to(DEVICE)                      # row 0 = negative word, row 1 = positive word

    def enc(texts):
        e = tok([ARAT5["prefix"] + t for t in texts], truncation=True, max_length=ARAT5["max_len"],
                padding=True, return_tensors="pt")
        return {k: v.to(DEVICE) for k, v in e.items()}

    def seq_logprob(model, e, labels):
        out = model(**e, labels=labels)
        lp = torch.log_softmax(out.logits.float(), -1)
        mask = labels != -100
        tok_lp = lp.gather(-1, labels.clamp(min=0).unsqueeze(-1)).squeeze(-1) * mask
        return tok_lp.sum(-1)

    def predict(model, texts):
        model.eval()
        scores = []
        with torch.no_grad():
            for i in range(0, len(texts), 32):
                e = enc(texts[i:i + 32])
                n = e["input_ids"].shape[0]
                ll = torch.stack([seq_logprob(model, e, lab[c].unsqueeze(0).expand(n, -1).contiguous()) for c in (0, 1)], 1)
                scores.append(torch.softmax(ll, -1)[:, 1].cpu())
        p = torch.cat(scores).numpy()
        return (p >= 0.5).astype(int), p

    def run_fn(cfg, split, seed):
        tr, va, te = (df.loc[split[k]] for k in ("train", "val", "test"))
        model = AutoModelForSeq2SeqLM.from_pretrained(ARAT5["model"]).to(DEVICE)
        total = sum(p.numel() for p in model.parameters())
        opt = Adafactor(model.parameters(), lr=cfg["lr"], scale_parameter=False,
                        relative_step=False, warmup_init=False)
        Xtr, ytr = tr[text_col].tolist(), tr["label"].to_numpy()
        rng = np.random.default_rng(seed)
        best_f1, best_state, best_epoch, bad = -1, None, 0, 0
        with Timer() as t:
            for epoch in range(1, ARAT5["max_epochs"] + 1):
                model.train()
                order = rng.permutation(len(Xtr))
                for i in range(0, len(order), ARAT5["batch_size"]):
                    idx = order[i:i + ARAT5["batch_size"]]
                    e = enc([Xtr[j] for j in idx])
                    labels = lab[torch.tensor(ytr[idx], device=DEVICE)]
                    opt.zero_grad()
                    loss = model(**e, labels=labels).loss
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    opt.step()
                f1 = metrics(va["label"].to_numpy(), predict(model, va[text_col].tolist())[0])["f1_macro"]
                print(f"    epoch {epoch}: val F1 {f1:.4f}", flush=True)
                if f1 > best_f1:
                    best_f1, best_epoch, bad = f1, epoch, 0
                    best_state = {k: v.detach().to("cpu", copy=True) for k, v in model.state_dict().items()}
                else:
                    bad += 1
                    if bad >= ARAT5["patience"]:
                        break
        model.load_state_dict(best_state)
        y_pred, score = predict(model, te[text_col].tolist())
        meta = {"hf_model": ARAT5["model"], "text_column": text_col, "best_epoch": best_epoch,
                "epochs_run": epoch, "early_stopped": epoch < ARAT5["max_epochs"], "val_f1": best_f1,
                "train_seconds": t.seconds, "peak_gpu_mb": t.peak_gpu_mb,
                "trainable_params": total, "total_params_base": total, "device": DEVICE,
                "prediction": "rank classification over the two label words"}
        del model, opt
        if DEVICE == "cuda":
            torch.cuda.empty_cache()
        return {"val_f1": best_f1, "test_ids": te["ID"].to_numpy(), "y_true": te["label"].to_numpy(),
                "y_pred": y_pred, "score": score, "meta": meta}
    return run_fn


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="AJGT")
    ap.add_argument("--tune_from", default=None)
    ap.add_argument("--seeds", nargs="+", type=int, default=None)
    a = ap.parse_args()
    log_environment()
    df = load_dataset(a.dataset)
    run_neural_protocol(a.dataset, "AraT5", "main", ARAT5["grid"], make_run_fn(df, MAIN_TEXT["arat5"]),
                        seeds=a.seeds, tune_from=a.tune_from)


if __name__ == "__main__":
    main()
