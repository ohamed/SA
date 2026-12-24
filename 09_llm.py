"""Instruction-tuned LLMs through prompting (zero-shot and few-shot), no training.

* Models: config.LLMS (7B instruction models, loaded in 4-bit).
* Prediction: the label word ("إيجابي" / "سلبي") with the higher log-likelihood as the
  assistant's answer (rank classification, as for AraT5). No free text is parsed.
* Zero-shot: every tweet is scored once (no training data is used), and the scores are then
  split into the same 15 test folds as all other models.
* Few-shot: for each seed x fold, k tweets (half positive, half negative) are drawn from that
  fold's TRAINING part and put in the prompt; the fold's 360 test tweets are scored.
* Everything is saved as it runs (scores cache per batch, predictions per fold), so a
  stopped Colab session continues where it stopped.

Model names in results: <LLM>-ZS and <LLM>-FS (e.g. ALLaM-ZS, Qwen-FS).

Usage:
  python 09_llm.py --dataset AJGT                       # both LLMs, zero- and few-shot
  python 09_llm.py --dataset AJGT --models Qwen --modes zero
  python 09_llm.py --dataset AJGT --limit 20            # quick test on 20 tweets (not saved as results)
"""
import argparse
import json
import sys
import time

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, ".")
from config import LLM, LLM_ALTERNATIVE_IDS, LLMS, MAIN_TEXT, N_FOLDS, RESULTS_DIR, SEEDS  # noqa: E402
from src.common import done, get_split, load_dataset, load_splits, log_environment, save_run  # noqa: E402

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def load_model(model_id, four_bit=True):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    try:
        tok = AutoTokenizer.from_pretrained(model_id)
    except Exception as e:  # noqa: BLE001  (e.g. ALLaM's sentencepiece file with a protobuf mismatch)
        print(f"fast tokenizer failed ({type(e).__name__}: {str(e)[:200]}); trying the slow tokenizer", flush=True)
        tok = AutoTokenizer.from_pretrained(model_id, use_fast=False, legacy=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    kw = {"dtype": torch.float16 if DEVICE == "cuda" else torch.float32}
    if four_bit and DEVICE == "cuda":
        from transformers import BitsAndBytesConfig
        kw["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.float16)
        kw["device_map"] = {"": 0}
    model = AutoModelForCausalLM.from_pretrained(model_id, **kw)
    if "device_map" not in kw:
        model.to(DEVICE)
    model.eval()
    return tok, model


def short(tok, text):
    ids = tok(text, add_special_tokens=False)["input_ids"][:LLM["max_tweet_tokens"]]
    return tok.decode(ids)


def build_prompt(tok, tweet, examples=None):
    """Prompt text up to the start of the assistant's answer."""
    lines = [LLM["instruction"], ""]
    for t, y in (examples or []):
        lines += [f"التغريدة: {t}", f"المشاعر: {LLM['label_words'][y]}", ""]
    lines += [f"التغريدة: {tweet}", "المشاعر:"]
    user = "\n".join(lines)
    if getattr(tok, "chat_template", None):
        return tok.apply_chat_template([{"role": "user", "content": user}], tokenize=False,
                                       add_generation_prompt=True)
    return user + " "


@torch.no_grad()
def score_batch(tok, model, prompts):
    """Return log P(positive word) - log P(negative word) for each prompt."""
    labels = [tok(LLM["label_words"][c], add_special_tokens=False)["input_ids"] for c in (0, 1)]
    seqs, spans = [], []
    for p in prompts:
        pid = tok(p, add_special_tokens=False)["input_ids"]
        if tok.bos_token_id is not None and (not pid or pid[0] != tok.bos_token_id) \
                and not getattr(tok, "chat_template", None):
            pid = [tok.bos_token_id] + pid
        for lab in labels:
            seqs.append(pid + lab)
            spans.append((len(pid), len(lab)))
    L = max(len(s) for s in seqs)
    pad = tok.pad_token_id
    ids = torch.full((len(seqs), L), pad, dtype=torch.long)
    att = torch.zeros((len(seqs), L), dtype=torch.long)
    for i, s in enumerate(seqs):                      # right padding: positions stay correct
        ids[i, :len(s)] = torch.tensor(s)
        att[i, :len(s)] = 1
    ids, att = ids.to(model.device), att.to(model.device)
    # Logits only at the label positions: the full (sequences x tokens x vocabulary) logit
    # tensor of a 150k-word vocabulary does not fit on a T4 for few-shot prompts.
    hidden = model.base_model(input_ids=ids, attention_mask=att).last_hidden_state
    head = model.get_output_embeddings()
    out = []
    for i, (start, n) in enumerate(spans):
        tgt = ids[i, start:start + n]
        logits = head(hidden[i, start - 1:start - 1 + n]).float()
        out.append(torch.log_softmax(logits, -1).gather(1, tgt[:, None]).sum().item())
    out = np.array(out).reshape(-1, 2)                # columns: negative, positive
    return out[:, 1] - out[:, 0]


def zero_shot(ds, name, tok, model, df, text_col, limit=None):
    model_name = f"{name}-ZS"
    if limit is None and all(done(ds, model_name, "main", s, f) for s in SEEDS for f in range(N_FOLDS)):
        print(f"[skip] {model_name}: all folds done", flush=True)
        return
    cache = RESULTS_DIR / "llm_cache" / f"{ds}_{model_name}_scores.csv"
    cache.parent.mkdir(parents=True, exist_ok=True)
    have = pd.read_csv(cache) if cache.exists() and limit is None else None
    have_ids = set() if have is None else set(have.ID)
    todo = df[~df.ID.isin(have_ids)]
    if limit:
        todo = todo.head(limit)
    bs = LLM["batch_zero"]
    if DEVICE == "cuda":
        torch.cuda.reset_peak_memory_stats()
    for i in range(0, len(todo), bs):
        b = todo.iloc[i:i + bs]
        t0 = time.time()
        s = score_batch(tok, model, [build_prompt(tok, short(tok, t)) for t in b[text_col]])
        sec = (time.time() - t0) / len(b)
        rows = pd.DataFrame({"ID": b.ID.values, "score_pos": s, "seconds": sec})
        if limit:
            have = rows if have is None else pd.concat([have, rows])
        else:
            rows.to_csv(cache, mode="a", header=not cache.exists(), index=False)
        print(f"  {model_name}: {min(i + bs, len(todo))}/{len(todo)} tweets", flush=True)
    peak = torch.cuda.max_memory_allocated() / 2**20 if DEVICE == "cuda" else None
    if limit:
        m = have.merge(df[["ID", "label"]], on="ID")
        acc = ((m.score_pos > 0).astype(int) == m.label).mean()
        print(f"[test run] {model_name}: accuracy on {len(m)} tweets = {acc:.3f}; "
              f"share predicted positive = {(m.score_pos > 0).mean():.2f}", flush=True)
        return
    sc = pd.read_csv(cache).drop_duplicates("ID").set_index("ID")
    assert len(sc) == len(df), f"cache has {len(sc)} of {len(df)} tweets"
    splits = load_splits(ds)
    lab = df.set_index("ID").label
    for seed in SEEDS:
        for fold in range(N_FOLDS):
            test = get_split(splits, seed, fold)["test"]
            s = sc.loc[test, "score_pos"].to_numpy()
            save_run(ds, model_name, "main", seed, fold, test, lab.loc[test].to_numpy(),
                     (s > 0).astype(int), score=s,
                     meta={"hf_model": LLMS[name], "revision": getattr(model.config, "_commit_hash", None), "mode": "zero-shot", "text_column": text_col,
                           "train_seconds": 0.0,
                           "inference_seconds": float(sc.loc[test, "seconds"].sum()),
                           "peak_gpu_mb": peak, "trainable_params": 0,
                           "total_params_base": sum(p.numel() for p in model.parameters()),
                           "prompt": LLM["instruction"], "label_words": LLM["label_words"]})


def few_shot(ds, name, tok, model, df, text_col, limit=None):
    model_name = f"{name}-FS"
    splits = load_splits(ds)
    d = df.set_index("ID")
    k = LLM["k_shot"]
    bs = LLM["batch_few"]
    for seed in SEEDS:
        for fold in range(N_FOLDS):
            if limit is None and done(ds, model_name, "main", seed, fold):
                continue
            sp = get_split(splits, seed, fold)
            rng = np.random.default_rng(seed * 100 + fold)
            tr = d.loc[sp["train"]]
            ex_ids = np.concatenate([rng.choice(tr.index[tr.label == c], k // 2, replace=False) for c in (1, 0)])
            rng.shuffle(ex_ids)
            examples = [(short(tok, d.loc[i, text_col]), int(d.loc[i, "label"])) for i in ex_ids]
            test = sp["test"][:limit] if limit else sp["test"]
            if DEVICE == "cuda":
                torch.cuda.reset_peak_memory_stats()
            t0 = time.time()
            scores = []
            for i in range(0, len(test), bs):
                b = test[i:i + bs]
                scores.append(score_batch(tok, model, [build_prompt(tok, short(tok, d.loc[j, text_col]), examples)
                                                       for j in b]))
            s = np.concatenate(scores)
            sec = time.time() - t0
            y = d.loc[test, "label"].to_numpy()
            if limit:
                print(f"[test run] {model_name}: accuracy on {len(test)} tweets = {((s > 0) == y).mean():.3f}; "
                      f"share predicted positive = {(s > 0).mean():.2f}", flush=True)
                return
            save_run(ds, model_name, "main", seed, fold, test, y, (s > 0).astype(int), score=s,
                     meta={"hf_model": LLMS[name], "revision": getattr(model.config, "_commit_hash", None), "mode": f"{k}-shot", "text_column": text_col,
                           "train_seconds": 0.0, "inference_seconds": sec,
                           "peak_gpu_mb": torch.cuda.max_memory_allocated() / 2**20 if DEVICE == "cuda" else None,
                           "trainable_params": 0,
                           "total_params_base": sum(p.numel() for p in model.parameters()),
                           "example_ids": [int(i) for i in ex_ids],
                           "prompt": LLM["instruction"], "label_words": LLM["label_words"]})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="AJGT")
    ap.add_argument("--models", nargs="+", default=list(LLMS))
    ap.add_argument("--modes", nargs="+", default=["zero", "few"], choices=["zero", "few"])
    ap.add_argument("--limit", type=int, default=None, help="quick test on N tweets; nothing is saved")
    ap.add_argument("--no_4bit", action="store_true")
    a = ap.parse_args()
    log_environment()
    df = load_dataset(a.dataset).reset_index(drop=True)
    text_col = MAIN_TEXT["transformer"]
    for name in a.models:
        for model_id in [LLMS[name]] + LLM_ALTERNATIVE_IDS.get(name, []):
            print(f"=== {name}: {model_id}", flush=True)
            try:
                tok, model = load_model(model_id, four_bit=not a.no_4bit)
                LLMS[name] = model_id          # the id actually used is saved with every run
                break
            except OSError as e:
                print(f"could not load {model_id}: {e}", flush=True)
        else:
            sys.exit(f"{name}: no model id could be loaded")
        print(f"revision: {getattr(model.config, '_commit_hash', None)}", flush=True)
        if "zero" in a.modes:
            zero_shot(a.dataset, name, tok, model, df, text_col, a.limit)
        if "few" in a.modes:
            few_shot(a.dataset, name, tok, model, df, text_col, a.limit)
        del model
        if DEVICE == "cuda":
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
