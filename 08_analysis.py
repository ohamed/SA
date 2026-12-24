"""Aggregate all runs into the tables and figures of the revised paper.

Reads results/preds/**. Writes results/tables/*.csv, results/tables/all_tables.xlsx and
results/figures/*.png. Safe to run at any time; it reports what is missing.

Tables
  T_main_{DS}           mean +- SD over 3 seeds x 5 folds (accuracy, macro P/R/F1), cost columns
  T_significance_{DS}   best model vs every other: corrected repeated k-fold t-test
                        (Nadeau & Bengio 2003; Bouckaert & Frank 2004), Holm-adjusted, and exact
                        McNemar tests on the pooled out-of-fold predictions of each seed
  T_lora_{DS}           every LoRA rank: share of trainable parameters, validation F1 (selection),
                        test F1 mean +- SD, time, memory; plus full fine-tuning
  T_lora_vs_full_{DS}   paired comparison LoRA (selected rank) vs full fine-tuning
  T_ablation_{DS}       preprocessing variants x models (macro-F1 mean +- SD)
  T_negation_{DS}       macro-F1 on tweets with vs without a negation word, per model
  T_tuning_{DS}         selected hyperparameters and early-stopping epochs
  T_variety_{DS}        MSA / Jordanian / Mixed / Other composition, Cohen's kappa, F1 per variety
  T_errors_{DS}         counts of manually coded error categories (after coding the error file)
  T_dataset             dataset description (from data/dataset_summary.csv)
"""
import json
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import cohen_kappa_score, f1_score
from statsmodels.stats.contingency_tables import mcnemar
from statsmodels.stats.multitest import multipletests

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, ".")
from config import DATA_DIR, LORA, N_FOLDS, RESULTS_DIR, SEEDS, TUNING_SEED  # noqa: E402
from src.common import load_dataset  # noqa: E402
from src.prep import NEGATIONS, normalise_letters  # noqa: E402

TAB, FIG = RESULTS_DIR / "tables", RESULTS_DIR / "figures"
TAB.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)

FAMILY = {"LR": "Classical ML", "NB": "Classical ML", "SVM": "Classical ML",
          "RF": "Ensemble", "XGB": "Ensemble", "LSTM": "Deep learning", "CNN-LSTM": "Deep learning",
          "AraBERT": "Transformer", "AraBERT-v02": "Transformer", "MARBERT": "Transformer", "CAMeLBERT": "Transformer",
          "MARBERT-LoRA": "Transformer (PEFT)", "AraT5": "Generative (fine-tuned)",
          "ALLaM-ZS": "LLM (prompting)", "ALLaM-FS": "LLM (prompting)",
          "Qwen-ZS": "LLM (prompting)", "Qwen-FS": "LLM (prompting)"}
ORDER = ["Classical ML", "Ensemble", "Deep learning", "Transformer", "Transformer (PEFT)",
         "Generative (fine-tuned)", "LLM (prompting)"]
METRICS = ["accuracy", "precision_macro", "recall_macro", "f1_macro"]
TABLES = {}


def family(m):
    return FAMILY.get(m, "Other")


def save(name, df):
    TABLES[name] = df
    df.to_csv(TAB / f"{name}.csv", index=False)


def pm(x, scale=100, d=2):
    x = np.asarray(x, dtype=float) * scale
    return f"{x.mean():.{d}f} ± {x.std(ddof=1):.{d}f}" if len(x) > 1 else f"{x.mean():.{d}f}"


# ------------------------------------------------------------------ loading --

def load_runs():
    rows = []
    for j in (RESULTS_DIR / "preds").glob("*/*/*/seed*_fold*.json"):
        m = json.loads(j.read_text())
        # identity is taken from the folder (copies of the selected LoRA rank live under "main")
        m["dataset"], m["model"], m["variant"] = j.parts[-4], j.parts[-3], j.parts[-2]
        m["pred_file"] = str(j.with_suffix(".csv"))
        rows.append(m)
    if not rows:
        sys.exit("no results found in results/preds")
    return pd.DataFrame(rows)


def load_preds(runs, ds, model, variant):
    sub = runs[(runs.dataset == ds) & (runs.model == model) & (runs.variant == variant)]
    out = []
    for _, r in sub.iterrows():
        d = pd.read_csv(r.pred_file)
        d["seed"], d["fold"] = r.seed, r.fold
        out.append(d)
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()


# ---------------------------------------------------------------- statistics --

def corrected_ttest(a, b, n_train, n_test):
    """Corrected repeated k-fold CV t-test (Bouckaert & Frank 2004) on paired fold scores."""
    d = np.asarray(a) - np.asarray(b)
    n = len(d)
    var = d.var(ddof=1)
    if var == 0:
        return d.mean(), np.nan, 1.0
    t = d.mean() / np.sqrt((1 / n + n_test / n_train) * var)
    p = 2 * stats.t.sf(abs(t), df=n - 1)
    return d.mean(), t, p


def mcnemar_by_seed(pa, pb):
    """Exact McNemar test on pooled out-of-fold predictions, one test per seed."""
    res = {}
    for s in sorted(set(pa.seed) & set(pb.seed)):
        a = pa[pa.seed == s].set_index("ID")
        b = pb[pb.seed == s].set_index("ID").loc[a.index]
        ca, cb = a.y_pred == a.y_true, b.y_pred == b.y_true
        table = [[int((ca & cb).sum()), int((ca & ~cb).sum())], [int((~ca & cb).sum()), int((~ca & ~cb).sum())]]
        res[s] = mcnemar(table, exact=True).pvalue
    return res


# ------------------------------------------------------------------- tables --

def main_table(runs, ds):
    sub = runs[(runs.dataset == ds) & (runs.variant == "main")]
    rows = []
    expected = len(SEEDS) * N_FOLDS
    for m, g in sub.groupby("model"):
        row = {"family": family(m), "model": m, "n_runs": len(g),
               "complete": len(g) == expected}
        for k in METRICS:
            row[k] = pm(g[f"test_{k}"])
            row[f"{k}_mean"] = g[f"test_{k}"].mean() * 100
            row[f"{k}_sd"] = g[f"test_{k}"].std(ddof=1) * 100
        row["constant_predictions_in_runs"] = int(g["test_pred_pos_share"].isin([0.0, 1.0]).sum())
        for c in ("train_seconds", "inference_seconds", "peak_gpu_mb"):
            if c in g:
                row[f"{c}_mean"] = g[c].astype(float).mean()
        if "train_seconds_incl_search" in g:
            row["train_seconds_incl_search_mean"] = g["train_seconds_incl_search"].astype(float).mean()
        for c in ("trainable_params", "trainable_share", "lora_share"):
            if c in g and g[c].notna().any():
                row[c] = g[c].dropna().iloc[0]
        rows.append(row)
    t = pd.DataFrame(rows)
    if t.empty:
        return t
    t["family_order"] = t.family.map({f: i for i, f in enumerate(ORDER)})
    t = t.sort_values(["family_order", "f1_macro_mean"], ascending=[True, False]).drop(columns="family_order")
    save(f"T_main_{ds}", t)
    return t


def significance(runs, ds, main):
    complete = main[main.complete]
    if len(complete) < 2:
        return
    best = complete.loc[complete.f1_macro_mean.idxmax(), "model"]
    sub = runs[(runs.dataset == ds) & (runs.variant == "main")]
    fb = sub[sub.model == best].set_index(["seed", "fold"]).sort_index()
    n_test = fb.n_test.iloc[0] if "n_test" in fb and fb.n_test.notna().any() else None
    n_total = len(load_dataset(ds))
    n_test = n_test or n_total / N_FOLDS
    n_train = n_total - n_test
    pbest = load_preds(runs, ds, best, "main")
    rows = []
    for m in complete.model:
        if m == best:
            continue
        fm = sub[sub.model == m].set_index(["seed", "fold"]).sort_index()
        idx = fb.index.intersection(fm.index)
        diff, t, p = corrected_ttest(fb.loc[idx, "test_f1_macro"], fm.loc[idx, "test_f1_macro"], n_train, n_test)
        mc = mcnemar_by_seed(pbest, load_preds(runs, ds, m, "main"))
        rows.append({"best_model": best, "compared_with": m, "mean_F1_difference_pp": diff * 100,
                     "corrected_t": t, "p_corrected_ttest": p,
                     **{f"p_mcnemar_seed{s}": v for s, v in mc.items()}})
    t = pd.DataFrame(rows)
    if len(t):
        t["p_corrected_ttest_holm"] = multipletests(t.p_corrected_ttest.fillna(1), method="holm")[1]
    save(f"T_significance_{ds}", t)


def lora_tables(runs, ds, main):
    sub = runs[(runs.dataset == ds) & (runs.model == "MARBERT-LoRA")]
    if sub.empty:
        return
    sel_path = RESULTS_DIR / "tuning" / ds / "MARBERT-LoRA" / "selected.json"
    sel = json.loads(sel_path.read_text()) if sel_path.exists() else {}
    val = {int(k): v for k, v in sel.get("all_mean_val_f1", {}).items()}
    rows = []
    for ci, cfg in enumerate(LORA["grid"]):
        g = sub[sub.variant == f"main_cfg{ci}"]
        if g.empty:
            continue
        rows.append({"method": "LoRA", "r": cfg["r"], "alpha": 2 * cfg["r"],
                     "lora_params": g.lora_params.iloc[0], "lora_share_pct": g.lora_share.iloc[0] * 100,
                     "trainable_share_pct_incl_head": g.trainable_share.iloc[0] * 100,
                     "mean_val_F1_seed42 (selection)": val.get(ci, np.nan) * 100,
                     "selected": ci == sel.get("config_index"), "n_runs": len(g),
                     "accuracy": pm(g.test_accuracy), "f1_macro": pm(g.test_f1_macro),
                     "train_seconds_mean": g.train_seconds.mean(), "peak_gpu_mb_mean": g.peak_gpu_mb.astype(float).mean(),
                     "best_epoch_mean": g.best_epoch.mean()})
    full = runs[(runs.dataset == ds) & (runs.model == LORA["base_model"]) & (runs.variant == "main")]
    if len(full):
        rows.append({"method": "Full fine-tuning", "r": None, "alpha": None, "lora_params": 0,
                     "lora_share_pct": 0, "trainable_share_pct_incl_head": 100, "n_runs": len(full),
                     "accuracy": pm(full.test_accuracy), "f1_macro": pm(full.test_f1_macro),
                     "train_seconds_mean": full.train_seconds.mean(),
                     "peak_gpu_mb_mean": full.peak_gpu_mb.astype(float).mean(), "best_epoch_mean": full.best_epoch.mean()})
    save(f"T_lora_{ds}", pd.DataFrame(rows))
    lsel = sub[sub.variant == "main"].set_index(["seed", "fold"]).sort_index()
    if len(full) and len(lsel):
        f = full.set_index(["seed", "fold"]).sort_index()
        idx = lsel.index.intersection(f.index)
        n_total = len(load_dataset(ds))
        diff, t, p = corrected_ttest(lsel.loc[idx, "test_f1_macro"], f.loc[idx, "test_f1_macro"],
                                     n_total * (1 - 1 / N_FOLDS), n_total / N_FOLDS)
        mc = mcnemar_by_seed(load_preds(runs, ds, "MARBERT-LoRA", "main"), load_preds(runs, ds, LORA["base_model"], "main"))
        save(f"T_lora_vs_full_{ds}", pd.DataFrame([{
            "LoRA_F1": pm(lsel.loc[idx, "test_f1_macro"]), "Full_FT_F1": pm(f.loc[idx, "test_f1_macro"]),
            "mean_difference_pp": diff * 100, "corrected_t": t, "p_corrected_ttest": p,
            **{f"p_mcnemar_seed{s}": v for s, v in mc.items()},
            "LoRA_time_s": lsel.train_seconds.mean(), "Full_time_s": f.train_seconds.mean(),
            "LoRA_peak_gpu_mb": lsel.peak_gpu_mb.astype(float).mean(), "Full_peak_gpu_mb": f.peak_gpu_mb.astype(float).mean()}]))


def ablation_table(runs, ds):
    from config import ABLATION_VARIANTS, MAIN_TEXT
    rows = []
    for m in runs[runs.dataset == ds].model.unique():
        row = {"model": m}
        for v in ABLATION_VARIANTS:
            g = runs[(runs.dataset == ds) & (runs.model == m) & (runs.variant == v)]
            if g.empty and family(m).startswith("Transformer") and v == MAIN_TEXT["transformer"]:
                g = runs[(runs.dataset == ds) & (runs.model == m) & (runs.variant == "main")]
            if len(g):
                row[v] = pm(g.test_f1_macro)
        if len(row) > 2:
            rows.append(row)
    if rows:
        save(f"T_ablation_{ds}", pd.DataFrame(rows))


def ablation_tests(runs, ds):
    """Each text variant against the main variant of the same model: corrected t-test (Holm within
    the model) and macro-F1 on tweets with and without negation (pooled per seed)."""
    from config import ABLATION_VARIANTS, MAIN_TEXT
    df = load_dataset(ds)
    neg = {normalise_letters(w) for w in NEGATIONS}
    has_neg = df.text_norm.map(lambda t: any(w in neg for w in t.split()))
    n_total = len(df)
    n_test = n_total / N_FOLDS
    n_train = n_total - n_test
    rows = []
    for m in runs[runs.dataset == ds].model.unique():
        main_v = MAIN_TEXT["transformer"] if family(m).startswith("Transformer") else MAIN_TEXT["classical"]
        def runs_of(v):
            g = runs[(runs.dataset == ds) & (runs.model == m) & (runs.variant == v)]
            if g.empty and v == main_v:
                g, v = runs[(runs.dataset == ds) & (runs.model == m) & (runs.variant == "main")], "main"
            return g.set_index(["seed", "fold"]).sort_index(), v
        base, base_v = runs_of(main_v)
        others = [v for v in ABLATION_VARIANTS if v != main_v
                  and len(runs[(runs.dataset == ds) & (runs.model == m) & (runs.variant == v)])]
        if base.empty or not others:
            continue
        pb = load_preds(runs, ds, m, base_v)
        def neg_f1(p, flag):
            p = p.assign(neg=p.ID.map(has_neg))
            return pm([f1_score(g.y_true, g.y_pred, average="macro") for _, g in p[p.neg == flag].groupby("seed")])
        block = [{"model": m, "variant": main_v, "role": "main", "mean_F1_difference_pp": 0.0,
                  "F1_with_negation": neg_f1(pb, True), "F1_without_negation": neg_f1(pb, False)}]
        for v in others:
            g, _ = runs_of(v)
            idx = base.index.intersection(g.index)
            diff, t, p = corrected_ttest(g.loc[idx, "test_f1_macro"], base.loc[idx, "test_f1_macro"], n_train, n_test)
            pv = load_preds(runs, ds, m, v)
            block.append({"model": m, "variant": v, "role": "ablation", "mean_F1_difference_pp": diff * 100,
                          "corrected_t": t, "p_corrected_ttest": p,
                          "F1_with_negation": neg_f1(pv, True), "F1_without_negation": neg_f1(pv, False)})
        b = pd.DataFrame(block)
        mask = b.role == "ablation"
        b.loc[mask, "p_holm_within_model"] = multipletests(b.loc[mask, "p_corrected_ttest"].fillna(1), method="holm")[1]
        rows.append(b)
    if rows:
        save(f"T_ablation_tests_{ds}", pd.concat(rows, ignore_index=True))


def top_group_tests(runs, ds, main, top_k=5):
    """Each of the top_k models (by mean macro-F1) against every model outside that group:
    corrected repeated k-fold t-test, Holm-adjusted over all these comparisons."""
    complete = main[main.complete].sort_values("f1_macro_mean", ascending=False)
    top, rest = list(complete.model[:top_k]), list(complete.model[top_k:])
    sub = runs[(runs.dataset == ds) & (runs.variant == "main")]
    n_total = len(load_dataset(ds))
    n_test = n_total / N_FOLDS
    n_train = n_total - n_test
    rows = []
    for a in top:
        fa = sub[sub.model == a].set_index(["seed", "fold"]).sort_index()
        for b in rest:
            fb = sub[sub.model == b].set_index(["seed", "fold"]).sort_index()
            idx = fa.index.intersection(fb.index)
            diff, t, p = corrected_ttest(fa.loc[idx, "test_f1_macro"], fb.loc[idx, "test_f1_macro"], n_train, n_test)
            rows.append({"model": a, "compared_with": b, "mean_F1_difference_pp": diff * 100,
                         "corrected_t": t, "p_corrected_ttest": p})
    t = pd.DataFrame(rows)
    t["p_corrected_ttest_holm"] = multipletests(t.p_corrected_ttest, method="holm")[1]
    save(f"T_top_group_tests_{ds}", t)


def negation_table(runs, ds):
    df = load_dataset(ds)
    neg = {normalise_letters(w) for w in NEGATIONS}
    has_neg = df.text_norm.map(lambda t: any(w in neg for w in t.split()))
    rows = []
    for m in runs[(runs.dataset == ds) & (runs.variant == "main")].model.unique():
        p = load_preds(runs, ds, m, "main")
        p["neg"] = p.ID.map(has_neg)
        res = {"model": m, "n_with_negation": int(has_neg.sum()), "n_without": int((~has_neg).sum())}
        for flag, name in ((True, "F1_with_negation"), (False, "F1_without_negation")):
            per_seed = [f1_score(g.y_true, g.y_pred, average="macro")
                        for _, g in p[p.neg == flag].groupby("seed")]
            res[name] = pm(per_seed)
        rows.append(res)
    if rows:
        save(f"T_negation_{ds}", pd.DataFrame(rows))


def tuning_table(runs, ds):
    rows = []
    sub = runs[(runs.dataset == ds) & (runs.variant == "main")]
    for m, g in sub.groupby("model"):
        row = {"model": m}
        if "best_params" in g and g.best_params.notna().any():
            row["selected (count over folds)"] = g.best_params.dropna().map(json.dumps).value_counts().to_dict()
        sel = RESULTS_DIR / "tuning" / ds / m / "selected.json"
        if sel.exists():
            s = json.loads(sel.read_text())
            row["selected config"] = s["config"]
            row["mean val F1 per config"] = s["all_mean_val_f1"]
        if "best_epoch" in g and g.best_epoch.notna().any():
            row["best_epoch mean (min-max)"] = f"{g.best_epoch.mean():.1f} ({g.best_epoch.min():.0f}-{g.best_epoch.max():.0f})"
            row["early_stopped_share"] = g.get("early_stopped", pd.Series(dtype=float)).astype(float).mean()
        rows.append(row)
    save(f"T_tuning_{ds}", pd.DataFrame(rows))


def variety_tables(runs, ds):
    ann = DATA_DIR / "annotation"
    a1, a2 = ann / f"{ds}_annotator_1.xlsx", ann / f"{ds}_annotator_2.xlsx"
    if not (a1.exists() and a2.exists()):   # the 150-tweet sample used in the paper
        a1, a2 = ann / "hand_check_150_annotator_1.xlsx", ann / "hand_check_150_annotator_2.xlsx"
    if not (a1.exists() and a2.exists()):
        print(f"[variety] {ds}: annotator files not found yet - skipped")
        return
    def read_ann(path):
        sheets = pd.ExcelFile(path).sheet_names
        d = pd.read_excel(path, sheet_name="annotate" if "annotate" in sheets else 0)
        return d.dropna(subset=["variety"]).set_index("ID")["variety"].astype(str).str.strip()
    x1, x2 = read_ann(a1), read_ann(a2)
    ids = x1.index.intersection(x2.index)
    if len(ids) < 2:
        print(f"[variety] {ds}: annotation not finished ({len(x1)} and {len(x2)} tweets labelled) - skipped")
        return
    x1, x2 = x1.loc[ids], x2.loc[ids]
    kappa = cohen_kappa_score(x1, x2)
    dis = x1 != x2
    df = load_dataset(ds)
    pd.DataFrame({"ID": ids[dis], "text": df.loc[ids[dis], "text"].to_numpy(),
                  "annotator_1": x1[dis].to_numpy(), "annotator_2": x2[dis].to_numpy(), "variety": ""}
                 ).to_excel(ann / f"{ds}_disagreements.xlsx", index=False)
    final = x1.copy()
    extra = {}
    adj = ann / f"{ds}_adjudicated.xlsx"
    if adj.exists():
        a = pd.read_excel(adj).set_index("ID")["variety"].astype(str).str.strip()
        final.loc[a.index] = a
    elif dis.any():
        print(f"[variety] {ds}: {dis.sum()} disagreements written; adjudicate them, then re-run")
        final = final[~dis]
    from statsmodels.stats.proportion import proportion_confint
    rows = []
    for v in sorted(final.unique()):
        k = int((final == v).sum())
        lo, hi = proportion_confint(k, len(final), alpha=0.05, method="wilson")
        rows.append({"variety": v, "n": k, "share_pct": 100 * k / len(final),
                     "ci95_low_pct": 100 * lo, "ci95_high_pct": 100 * hi})
    lex = RESULTS_DIR / f"variety_lexicon_{ds}.csv"   # written by 06_dialect_lexicon.py
    if lex.exists():
        lx = pd.read_csv(lex).set_index("ID")["lexicon_variety"].loc[final.index]
        known = final[~final.isin(["Unclear"])]
        human_dial = ~known.isin(["MSA"])
        lex_dial = lx.loc[known.index] != "no marker"
        extra["lexicon_sensitivity_pct"] = 100 * (lex_dial & human_dial).sum() / max(human_dial.sum(), 1)
        extra["lexicon_specificity_pct"] = 100 * (~lex_dial & ~human_dial).sum() / max((~human_dial).sum(), 1)
    auto = ann / f"{ds}_variety_auto.csv"
    if auto.exists():
        au = pd.read_csv(auto, encoding="utf-8-sig").set_index("ID")["auto_variety"]
        au = au.replace({"Other Levantine": "Other dialect"}).loc[final.index]
        extra["kappa_auto_vs_final"] = cohen_kappa_score(au, final)
    comp = pd.DataFrame(rows)
    comp["kappa_annotators"] = kappa
    comp["n_disagreements"] = int(dis.sum())
    for k, v in extra.items():
        comp[k] = v
    save(f"T_variety_composition_{ds}", comp)
    res = []
    for m in runs[(runs.dataset == ds) & (runs.variant == "main")].model.unique():
        p = load_preds(runs, ds, m, "main")
        p["variety"] = p.ID.map(final)
        row = {"model": m}
        for v, g in p.dropna(subset=["variety"]).groupby("variety"):
            row[f"F1_{v}"] = pm([f1_score(h.y_true, h.y_pred, average="macro") for _, h in g.groupby("seed")])
        res.append(row)
    save(f"T_variety_{ds}", pd.DataFrame(res))


def error_files(runs, ds, model="MARBERT"):
    """Write the tweets the model misclassifies in every seed, for manual error coding."""
    p = load_preds(runs, ds, model, "main")
    if p.empty:
        return
    df = load_dataset(ds)
    wrong = p.assign(err=p.y_pred != p.y_true).groupby("ID").agg(
        n_seeds_wrong=("err", "sum"), n_seeds=("seed", "nunique"), gold=("y_true", "first"),
        pred_majority=("y_pred", lambda s: int(s.mean() >= 0.5)))
    wrong = wrong[wrong.n_seeds_wrong > 0].reset_index()
    wrong["text"] = wrong.ID.map(df.text)
    wrong["has_negation"] = wrong.ID.map(df.text_norm).map(
        lambda t: any(w in {normalise_letters(n) for n in NEGATIONS} for w in t.split()))
    wrong["error_type"] = ""
    wrong["note"] = ""
    path = RESULTS_DIR / f"errors_{ds}_{model}.xlsx"
    coded = RESULTS_DIR / f"errors_{ds}_{model}_coded.xlsx"
    if not path.exists():
        wrong.sort_values("n_seeds_wrong", ascending=False).to_excel(path, index=False)
    if coded.exists():
        c = pd.read_excel(coded)
        c = c[c.n_seeds_wrong == c.n_seeds]          # errors made in every seed
        t = c.error_type.fillna("uncoded").str.split(r"\s*[;+]\s*").explode().value_counts().reset_index()
        t.columns = ["error_type", "n"]
        t["share_pct"] = 100 * t.n / len(c)
        t["n_persistent_errors"] = len(c)
        save(f"T_errors_{ds}", t)


# ------------------------------------------------------------------ figures --

def fig_main(main, ds):
    if main.empty:
        return
    t = main.copy()
    colors = {f: c for f, c in zip(ORDER, ["#4C72B0", "#8172B3", "#DD8452", "#55A868", "#2E8B57", "#C44E52", "#937860"])}
    fig, ax = plt.subplots(figsize=(max(8, 0.6 * len(t)), 4.5))
    x = np.arange(len(t))
    ax.bar(x, t.f1_macro_mean, yerr=t.f1_macro_sd, capsize=3,
           color=[colors.get(f, "grey") for f in t.family], edgecolor="black", linewidth=0.5)
    for i, (m, s) in enumerate(zip(t.f1_macro_mean, t.f1_macro_sd)):
        ax.text(i, m + s + 0.8, f"{m:.1f}", ha="center", fontsize=8)
    ax.set_xticks(x)
    names = {"AraBERT": "AraBERT v0.1", "AraBERT-v02": "AraBERT v02", "MARBERT-LoRA": "MARBERT + LoRA",
             "ALLaM-ZS": "ALLaM zero-shot", "ALLaM-FS": "ALLaM 8-shot",
             "Qwen-ZS": "Qwen2.5 zero-shot", "Qwen-FS": "Qwen2.5 8-shot"}
    ax.set_xticklabels([names.get(m, m) for m in t.model], rotation=40, ha="right", fontsize=8)
    ax.set_ylabel("Macro F1 (%), mean ± SD over 15 test folds")
    ax.set_ylim(0, 105)
    handles = [plt.Rectangle((0, 0), 1, 1, color=colors[f]) for f in ORDER if f in set(t.family)]
    ax.legend(handles, [f for f in ORDER if f in set(t.family)], fontsize=7, loc="lower center",
              bbox_to_anchor=(0.5, 1.0), ncol=3, frameon=False)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIG / f"F_main_{ds}.png", dpi=300)
    plt.close(fig)


def fig_lora(ds):
    if f"T_lora_{ds}" not in TABLES:
        return
    t = TABLES[f"T_lora_{ds}"]
    t = t[t.method == "LoRA"]
    if t.empty:
        return
    mean = t.f1_macro.str.split(" ± ").str[0].astype(float)
    sd = t.f1_macro.str.split(" ± ").str[1].astype(float) if t.f1_macro.str.contains("±").all() else 0
    fig, ax = plt.subplots(figsize=(5, 3.5))
    ax.errorbar(t.r.astype(int), mean, yerr=sd, marker="o", capsize=3, label="LoRA (test, mean ± SD)")
    ax.plot(t.r.astype(int), t["mean_val_F1_seed42 (selection)"], "s--", label="LoRA (validation)")
    full = TABLES[f"T_lora_{ds}"]
    full = full[full.method == "Full fine-tuning"]
    if len(full):
        ax.axhline(float(full.f1_macro.iloc[0].split(" ± ")[0]), color="grey", ls=":", label="Full fine-tuning (test)")
    ax.set_xscale("log", base=2)
    ax.set_xticks(t.r.astype(int))
    ax.set_xticklabels([str(int(r)) for r in t.r])
    ax.set_xlabel("LoRA rank r")
    ax.set_ylabel("Macro F1 (%)")
    ax.legend(fontsize=7)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIG / f"F_lora_{ds}.png", dpi=300)
    plt.close(fig)


def main():
    runs = load_runs()
    summ = DATA_DIR / "dataset_summary.csv"
    if summ.exists():
        save("T_dataset", pd.read_csv(summ))
    for ds in sorted(runs.dataset.unique()):
        print(f"== {ds}")
        mt = main_table(runs, ds)
        if not mt.empty:
            print(mt[["family", "model", "n_runs", "accuracy", "f1_macro"]].to_string(index=False))
            bad = mt[~mt.complete]
            if len(bad):
                print("INCOMPLETE:", dict(zip(bad.model, bad.n_runs)))
        significance(runs, ds, mt)
        top_group_tests(runs, ds, mt)
        lora_tables(runs, ds, mt)
        ablation_table(runs, ds)
        ablation_tests(runs, ds)
        negation_table(runs, ds)
        tuning_table(runs, ds)
        variety_tables(runs, ds)
        error_files(runs, ds)
        fig_main(mt, ds)
        fig_lora(ds)
    with pd.ExcelWriter(TAB / "all_tables.xlsx") as w:
        for name, t in TABLES.items():
            t.astype(str).to_excel(w, sheet_name=name[:31], index=False)
    print(f"tables -> {TAB}\nfigures -> {FIG}")


if __name__ == "__main__":
    main()
