"""Shared helpers: data and splits, seeding, metrics, saving predictions, tuning bookkeeping."""
import json
import os
import platform
import random
import shutil
import subprocess
import sys
import time

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

from config import (DATA_DIR, N_FOLDS, RESULTS_DIR, SEEDS, TUNING_SEED)

# ---------------------------------------------------------------- data -------

def load_dataset(name):
    """Preprocessed table: ID, label (0 = negative, 1 = positive), text, text_* variants."""
    path = DATA_DIR / f"{name}_preprocessed.csv"
    if not path.exists():
        sys.exit(f"{path} not found - run 01_prepare_data.py first")
    df = pd.read_csv(path, keep_default_na=False, encoding="utf-8-sig")
    return df.set_index("ID", drop=False)


def load_splits(name):
    return pd.read_csv(DATA_DIR / f"splits_{name}.csv")


def get_split(splits, seed, fold):
    s = splits[(splits.seed == seed) & (splits.fold == fold)]
    return {role: s.loc[s.role == role, "ID"].to_numpy() for role in ("train", "val", "test")}


# ---------------------------------------------------------- reproducibility --

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.use_deterministic_algorithms(True, warn_only=True)
    except ImportError:
        pass


def log_environment():
    """Write the software/hardware environment once per machine (for the reproducibility statement)."""
    out = RESULTS_DIR / "environment"
    out.mkdir(parents=True, exist_ok=True)
    info = {"python": sys.version, "platform": platform.platform(), "time": time.ctime()}
    try:
        import torch
        info["torch"] = torch.__version__
        info["cuda"] = torch.version.cuda
        info["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none"
    except ImportError:
        pass
    tag = f"{platform.node()}_{info.get('gpu', 'cpu')}".replace(" ", "_").replace("/", "_")
    (out / f"env_{tag}.json").write_text(json.dumps(info, indent=2))
    freeze = subprocess.run([sys.executable, "-m", "pip", "freeze"], capture_output=True, text=True).stdout
    (out / f"pip_freeze_{tag}.txt").write_text(freeze)


# ------------------------------------------------------------------ metrics --

def metrics(y_true, y_pred):
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision_macro": precision_score(y_true, y_pred, average="macro", zero_division=0),
        "recall_macro": recall_score(y_true, y_pred, average="macro", zero_division=0),
        "f1_macro": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "f1_neg": f1_score(y_true, y_pred, pos_label=0, zero_division=0),
        "f1_pos": f1_score(y_true, y_pred, pos_label=1, zero_division=0),
        "pred_pos_share": float(np.mean(y_pred)),    # 0 or 1 reveals a constant classifier
    }


# -------------------------------------------------------------- bookkeeping --

def pred_path(ds, model, variant, seed, fold):
    return RESULTS_DIR / "preds" / ds / model / variant / f"seed{seed}_fold{fold}.csv"


def done(ds, model, variant, seed, fold):
    return pred_path(ds, model, variant, seed, fold).exists()


def save_run(ds, model, variant, seed, fold, ids, y_true, y_pred, score=None, meta=None):
    """Save per-tweet test predictions + a JSON with the run's settings, cost and metrics."""
    p = pred_path(ds, model, variant, seed, fold)
    p.parent.mkdir(parents=True, exist_ok=True)
    out = pd.DataFrame({"ID": ids, "y_true": y_true, "y_pred": y_pred})
    if score is not None:
        out["score_pos"] = score
    out.to_csv(p, index=False)
    meta = dict(meta or {})
    meta.update({"dataset": ds, "model": model, "variant": variant, "seed": seed, "fold": fold,
                 **{f"test_{k}": v for k, v in metrics(y_true, y_pred).items()}})
    p.with_suffix(".json").write_text(json.dumps(meta, indent=2, default=str))
    m = meta
    print(f"  saved {ds}/{model}/{variant} seed{seed} fold{fold}: "
          f"acc={m['test_accuracy']:.4f} F1={m['test_f1_macro']:.4f}", flush=True)


class Timer:
    """Wall-clock time and peak GPU memory of a block."""
    def __enter__(self):
        self.t0 = time.time()
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()
        except ImportError:
            pass
        return self

    def __exit__(self, *a):
        self.seconds = time.time() - self.t0
        self.peak_gpu_mb = None
        try:
            import torch
            if torch.cuda.is_available():
                self.peak_gpu_mb = torch.cuda.max_memory_allocated() / 2**20
        except ImportError:
            pass


# ------------------------------------------------- neural tuning workflow ---

def tuning_dir(ds, model):
    d = RESULTS_DIR / "tuning" / ds / model
    d.mkdir(parents=True, exist_ok=True)
    return d


def run_neural_protocol(ds, model, variant, grid, run_fn, seeds=None, eval_all_configs=False,
                        tune_from=None):
    """Two-stage protocol used for every neural model.

    Stage 1 (tuning): every config in `grid` is trained on the 5 folds of TUNING_SEED; the config
    with the highest MEAN VALIDATION macro-F1 is selected. Test folds are not looked at.
    Stage 2 (evaluation): the selected config is run for every seed x fold. Seed-42 runs from
    stage 1 are reused (their test predictions were stored but not used for selection).

    run_fn(cfg, split, seed) must return a dict with keys
        val_f1, test_ids, y_true, y_pred, score (or None), meta (dict).
    tune_from: name of another dataset whose selected config is reused (no tuning on this one).
    """
    seeds = seeds or SEEDS
    splits = load_splits(ds)
    tdir = tuning_dir(ds, model + ("" if variant == "main" else f"__{variant}"))
    log = tdir / "tuning_log.csv"

    if tune_from:
        sel = json.loads((tuning_dir(tune_from, model) / "selected.json").read_text())
        best_idx = sel["config_index"]
        print(f"[{model}] reusing config selected on {tune_from}: {grid[best_idx]}")
    else:
        rows = pd.read_csv(log).to_dict("records") if log.exists() else []
        finished = {(r["config_index"], r["fold"]) for r in rows}
        for ci, cfg in enumerate(grid):
            for fold in range(N_FOLDS):
                if (ci, fold) in finished:
                    continue
                print(f"[tuning {ds}/{model}/{variant}] config {ci} {cfg} fold {fold}", flush=True)
                set_seed(TUNING_SEED)
                r = run_fn(cfg, get_split(splits, TUNING_SEED, fold), TUNING_SEED)
                tmp = tdir / f"cfg{ci}_fold{fold}.csv"
                pd.DataFrame({"ID": r["test_ids"], "y_true": r["y_true"], "y_pred": r["y_pred"],
                              **({"score_pos": r["score"]} if r["score"] is not None else {})}
                             ).to_csv(tmp, index=False)
                (tdir / f"cfg{ci}_fold{fold}.json").write_text(json.dumps(r["meta"], default=str))
                rows.append({"config_index": ci, "config": json.dumps(cfg), "fold": fold,
                             "val_f1": r["val_f1"],
                             "test_f1_NOT_USED_FOR_SELECTION": metrics(r["y_true"], r["y_pred"])["f1_macro"]})
                pd.DataFrame(rows).to_csv(log, index=False)
        summary = pd.DataFrame(rows).groupby("config_index").val_f1.mean()
        best_idx = int(summary.idxmax())
        (tdir / "selected.json").write_text(json.dumps(
            {"config_index": best_idx, "config": grid[best_idx],
             "mean_val_f1": float(summary.max()),
             "all_mean_val_f1": {int(k): float(v) for k, v in summary.items()}}, indent=2))
        print(f"[{model}] selected config {best_idx}: {grid[best_idx]} (mean val F1 {summary.max():.4f})")

    configs = range(len(grid)) if eval_all_configs else [best_idx]
    name = model
    for ci in configs:
        var = variant if not eval_all_configs else f"{variant}_cfg{ci}"
        for seed in seeds:
            for fold in range(N_FOLDS):
                if done(ds, name, var, seed, fold):
                    continue
                tmp = tdir / f"cfg{ci}_fold{fold}.csv"
                if seed == TUNING_SEED and tmp.exists() and not tune_from:
                    d = pd.read_csv(tmp)
                    meta = json.loads((tdir / f"cfg{ci}_fold{fold}.json").read_text())
                    meta.update({"config": grid[ci], "selected": ci == best_idx})
                    save_run(ds, name, var, seed, fold, d.ID, d.y_true, d.y_pred,
                             d.get("score_pos"), meta)
                    continue
                print(f"[eval {ds}/{model}/{var}] seed {seed} fold {fold}", flush=True)
                set_seed(seed)
                r = run_fn(grid[ci], get_split(splits, seed, fold), seed)
                r["meta"].update({"config": grid[ci], "selected": ci == best_idx})
                save_run(ds, name, var, seed, fold, r["test_ids"], r["y_true"], r["y_pred"],
                         r["score"], r["meta"])

    if eval_all_configs:   # the selected config is also stored under the plain variant name
        src = RESULTS_DIR / "preds" / ds / name / f"{variant}_cfg{best_idx}"
        dst = RESULTS_DIR / "preds" / ds / name / variant
        if src.exists():
            shutil.copytree(src, dst, dirs_exist_ok=True)


def cleanup(path):
    shutil.rmtree(path, ignore_errors=True)
