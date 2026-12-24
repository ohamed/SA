"""Arabic transformers (AraBERT, MARBERT, CAMeLBERT): full fine-tuning and LoRA.

Full fine-tuning: AdamW, linear warm-up (10%), gradient clipping, up to 10 epochs with early
stopping (patience 2) on validation macro-F1; learning rate chosen from 4 values on validation.
LoRA (on MARBERT): rank chosen from {8, 16, 32, 64} on validation (alpha = 2r); every rank is also
evaluated on all seeds/folds so the paper can show the full rank table.

Usage:
  python 04_transformers.py --dataset AJGT                          # 3 models, full fine-tuning
  python 04_transformers.py --dataset AJGT --lora                   # MARBERT + LoRA
  python 04_transformers.py --dataset AJGT --models MARBERT --ablation   # preprocessing ablation
"""
import argparse
import sys

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

sys.path.insert(0, ".")
from config import ABLATION_VARIANTS, LORA, MAIN_TEXT, TRANSFORMER_TRAIN, TRANSFORMERS  # noqa: E402
from src.common import Timer, load_dataset, log_environment, metrics, run_neural_protocol  # noqa: E402

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
USE_AMP = DEVICE == "cuda"


def batches(texts, labels, tok, bs, max_len, order):
    for i in range(0, len(order), bs):
        idx = order[i:i + bs]
        enc = tok([texts[j] for j in idx], truncation=True, max_length=max_len,
                  padding=True, return_tensors="pt")
        yield {k: v.to(DEVICE) for k, v in enc.items()}, torch.tensor(labels[idx]).to(DEVICE)


def predict(model, tok, texts, max_len):
    model.eval()
    probs = []
    dummy = np.zeros(len(texts), dtype=int)
    with torch.no_grad():
        for enc, _ in batches(texts, dummy, tok, 64, max_len, np.arange(len(texts))):
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=USE_AMP):
                logits = model(**enc).logits
            probs.append(torch.softmax(logits.float(), -1)[:, 1].cpu())
    p = torch.cat(probs).numpy()
    return (p >= 0.5).astype(int), p


def make_run_fn(df, model_name, text_col, lora=False):
    hf_id = TRANSFORMERS[model_name]
    tok = AutoTokenizer.from_pretrained(hf_id)
    T = TRANSFORMER_TRAIN

    def run_fn(cfg, split, seed):
        tr, va, te = (df.loc[split[k]] for k in ("train", "val", "test"))
        model = AutoModelForSequenceClassification.from_pretrained(hf_id, num_labels=2)
        total_params = sum(p.numel() for p in model.parameters())
        lr, max_epochs, patience = cfg.get("lr"), T["max_epochs"], T["patience"]
        if lora:
            from peft import LoraConfig, TaskType, get_peft_model
            pc = LoraConfig(task_type=TaskType.SEQ_CLS, r=cfg["r"], lora_alpha=2 * cfg["r"],
                            lora_dropout=LORA["lora_dropout"], target_modules=LORA["target_modules"])
            model = get_peft_model(model, pc)
            lr, max_epochs, patience = LORA["lr"], LORA["max_epochs"], LORA["patience"]
        model.to(DEVICE)
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        lora_only = sum(p.numel() for n, p in model.named_parameters() if p.requires_grad and "lora_" in n)

        params = [p for p in model.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(params, lr=lr, weight_decay=T["weight_decay"])
        steps = max_epochs * int(np.ceil(len(tr) / T["batch_size"]))
        sched = get_linear_schedule_with_warmup(opt, int(T["warmup_ratio"] * steps), steps)
        scaler = torch.amp.GradScaler("cuda", enabled=USE_AMP)
        Xtr, ytr = tr[text_col].tolist(), tr["label"].to_numpy()
        rng = np.random.default_rng(seed)
        best_f1, best_state, best_epoch, bad = -1, None, 0, 0
        with Timer() as t:
            for epoch in range(1, max_epochs + 1):
                model.train()
                for enc, y in batches(Xtr, ytr, tok, T["batch_size"], T["max_len"], rng.permutation(len(Xtr))):
                    opt.zero_grad()
                    with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=USE_AMP):
                        loss = torch.nn.functional.cross_entropy(model(**enc).logits.float(), y)
                    scaler.scale(loss).backward()
                    scaler.unscale_(opt)
                    torch.nn.utils.clip_grad_norm_(params, T["grad_clip"])
                    scaler.step(opt)
                    scaler.update()
                    sched.step()
                f1 = metrics(va["label"].to_numpy(), predict(model, tok, va[text_col].tolist(), T["max_len"])[0])["f1_macro"]
                print(f"    epoch {epoch}: val F1 {f1:.4f}", flush=True)
                if f1 > best_f1:
                    best_f1, best_epoch, bad = f1, epoch, 0
                    best_state = {k: v.detach().to("cpu", copy=True)
                                  for k, v in model.state_dict().items()
                                  if not lora or any(p in k for p in ("lora_", "classifier", "score"))}
                else:
                    bad += 1
                    if bad >= patience:
                        break
        model.load_state_dict(best_state, strict=not lora)
        y_pred, score = predict(model, tok, te[text_col].tolist(), T["max_len"])
        meta = {"hf_model": hf_id, "text_column": text_col, "lr": lr, "best_epoch": best_epoch,
                "epochs_run": epoch, "early_stopped": epoch < max_epochs, "val_f1": best_f1,
                "train_seconds": t.seconds, "peak_gpu_mb": t.peak_gpu_mb,
                "total_params_base": total_params, "trainable_params": trainable,
                "trainable_share": trainable / total_params, "lora_params": lora_only,
                "lora_share": lora_only / total_params, "device": DEVICE,
                "gpu": torch.cuda.get_device_name(0) if DEVICE == "cuda" else "cpu"}
        del model, opt
        if DEVICE == "cuda":
            torch.cuda.empty_cache()
        return {"val_f1": best_f1, "test_ids": te["ID"].to_numpy(), "y_true": te["label"].to_numpy(),
                "y_pred": y_pred, "score": score, "meta": meta}
    return run_fn


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="AJGT")
    ap.add_argument("--models", nargs="+", default=list(TRANSFORMERS))
    ap.add_argument("--lora", action="store_true")
    ap.add_argument("--ablation", action="store_true")
    ap.add_argument("--tune_from", default=None)
    ap.add_argument("--seeds", nargs="+", type=int, default=None)
    a = ap.parse_args()
    log_environment()
    df = load_dataset(a.dataset)
    main_col = MAIN_TEXT["transformer"]

    if a.lora:
        m = LORA["base_model"]
        run_fn = make_run_fn(df, m, main_col, lora=True)
        run_neural_protocol(a.dataset, f"{m}-LoRA", "main", LORA["grid"], run_fn, seeds=a.seeds,
                            eval_all_configs=not a.tune_from, tune_from=a.tune_from)
        return
    for m in a.models:
        if a.ablation:   # uses the learning rate selected for the main run on the same dataset
            for col in ABLATION_VARIANTS:
                if col == main_col:
                    continue
                run_fn = make_run_fn(df, m, col)
                run_neural_protocol(a.dataset, m, col, TRANSFORMER_TRAIN["grid"], run_fn,
                                    seeds=a.seeds, tune_from=a.tune_from or a.dataset)
        else:
            run_fn = make_run_fn(df, m, main_col)
            run_neural_protocol(a.dataset, m, "main", TRANSFORMER_TRAIN["grid"], run_fn,
                                seeds=a.seeds, tune_from=a.tune_from)


if __name__ == "__main__":
    main()
