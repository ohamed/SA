"""Classical ML and ensemble models (LR, NB, SVM, RF, XGBoost) on TF-IDF features.

Protocol: for every seed x outer fold, hyperparameters are selected by an inner stratified 5-fold
cross-validation on the training part (train + validation, the test fold is never seen), with
macro-F1 as the criterion. Each model has 4 candidate configurations (config.CLASSICAL_GRIDS).

Usage:
  python 02_classical.py --dataset AJGT                 # main results (config.MAIN_TEXT['classical'])
  python 02_classical.py --dataset AJGT --ablation      # all preprocessing variants
"""
import argparse
import sys

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC
from xgboost import XGBClassifier

sys.path.insert(0, ".")
from config import ABLATION_VARIANTS, CLASSICAL_GRIDS, MAIN_TEXT, N_FOLDS, SEEDS, TFIDF  # noqa: E402
from src.common import (Timer, done, get_split, load_dataset, load_splits, log_environment,  # noqa: E402
                        save_run, set_seed)


def make_model(name, seed):
    if name == "LR":
        return LogisticRegression(solver="liblinear", max_iter=2000, random_state=seed)
    if name == "NB":
        return MultinomialNB()
    if name == "SVM":
        return LinearSVC(max_iter=20000, random_state=seed)
    if name == "RF":
        return RandomForestClassifier(n_jobs=-1, random_state=seed)
    if name == "XGB":
        return XGBClassifier(n_estimators=500, subsample=0.8, colsample_bytree=0.8,
                             objective="binary:logistic", eval_metric="logloss",
                             tree_method="hist", n_jobs=-1, random_state=seed)
    raise ValueError(name)


def run_one(df, splits, ds, model_name, text_col, variant, seed, fold):
    if done(ds, model_name, variant, seed, fold):
        return
    set_seed(seed)
    sp = get_split(splits, seed, fold)
    train_ids = np.concatenate([sp["train"], sp["val"]])   # inner CV replaces the validation part
    X_tr, y_tr = df.loc[train_ids, text_col].to_numpy(), df.loc[train_ids, "label"].to_numpy()
    X_te, y_te = df.loc[sp["test"], text_col].to_numpy(), df.loc[sp["test"], "label"].to_numpy()

    pipe = Pipeline([("tfidf", TfidfVectorizer(**TFIDF)), ("clf", make_model(model_name, seed))])
    grid = {f"clf__{k}": v for k, v in CLASSICAL_GRIDS[model_name].items()}
    inner = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    search = GridSearchCV(pipe, grid, cv=inner, scoring="f1_macro", n_jobs=-1, refit=True)
    with Timer() as t:
        search.fit(X_tr, y_tr)
    y_pred = search.predict(X_te)
    if hasattr(search.best_estimator_, "predict_proba"):
        score = search.predict_proba(X_te)[:, 1]
    else:
        score = search.decision_function(X_te)
    meta = {"text_column": text_col, "best_params": search.best_params_,
            "inner_cv_f1": float(search.best_score_), "train_seconds_incl_search": t.seconds,
            "n_train": len(train_ids), "n_test": len(sp["test"])}
    save_run(ds, model_name, variant, seed, fold, sp["test"], y_te, y_pred, score, meta)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="AJGT")
    ap.add_argument("--models", nargs="+", default=list(CLASSICAL_GRIDS))
    ap.add_argument("--ablation", action="store_true")
    a = ap.parse_args()
    log_environment()
    df, splits = load_dataset(a.dataset), load_splits(a.dataset)
    jobs = [(c, c) for c in ABLATION_VARIANTS] if a.ablation else [(MAIN_TEXT["classical"], "main")]
    for text_col, variant in jobs:
        for m in a.models:
            for seed in SEEDS:
                for fold in range(N_FOLDS):
                    run_one(df, splits, a.dataset, m, text_col, variant, seed, fold)


if __name__ == "__main__":
    main()
