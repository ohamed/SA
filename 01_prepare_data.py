"""Build the preprocessed datasets and the fixed train/validation/test splits.

Outputs (in data/):
  {DS}_raw.csv           ID, label (1 = positive, 0 = negative), original text (after de-duplication)
  {DS}_preprocessed.csv  ID, label, text (original), text_clean, text_norm,
                         text_norm_stop_keepneg, text_norm_stop_all
  splits_{DS}.csv        ID, seed, fold, role (train/val/test) for every seed x fold
  dataset_summary.csv    sizes, class counts, duplicates removed, tweet length, words removed by
                         each preprocessing variant, negation words deleted by the original pipeline

The raw file is read from data/raw/AJGT.xlsx.
"""
import sys

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split

sys.path.insert(0, ".")
from config import DATA_DIR, N_FOLDS, RAW_DIR, SEEDS, VAL_FRACTION  # noqa: E402
from src.prep import NEGATIONS, add_all_variants, clean, normalise_letters  # noqa: E402


def load_ajgt():
    d = pd.read_excel(RAW_DIR / "AJGT.xlsx")
    return pd.DataFrame({"ID": d["ID"].astype(int), "text": d["Feed"].astype(str).str.strip(),
                         "label": (d["Sentiment"].str.strip() == "Positive").astype(int)})


def deduplicate(df):
    """Remove exact duplicates (after URL/mention cleaning). Duplicates with conflicting labels are
    all removed. Returns the cleaned frame and counts for the dataset description."""
    key = df["text"].map(clean)
    n_labels = df.groupby(key)["label"].transform("nunique")
    conflicting = n_labels > 1
    df2 = df[~conflicting].copy()
    key2 = key[~conflicting]
    dup = key2.duplicated(keep="first")
    df2 = df2[~dup]
    empty = df2["text"].map(clean).str.len() == 0
    df2 = df2[~empty]
    return df2.reset_index(drop=True), int(dup.sum()), int(conflicting.sum()), int(empty.sum())


def make_splits(df):
    rows = []
    for seed in SEEDS:
        skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=seed)
        for fold, (tr_idx, te_idx) in enumerate(skf.split(df, df["label"])):
            tr_idx, va_idx = train_test_split(tr_idx, test_size=VAL_FRACTION,
                                              stratify=df["label"].iloc[tr_idx],
                                              random_state=seed * 100 + fold)
            for role, idx in (("train", tr_idx), ("val", va_idx), ("test", te_idx)):
                rows.append(pd.DataFrame({"ID": df["ID"].iloc[idx].to_numpy(), "seed": seed,
                                          "fold": fold, "role": role}))
    return pd.concat(rows, ignore_index=True)


def summary_row(name, df, n_dup, n_conf, n_empty):
    neg_norm = {normalise_letters(w) for w in NEGATIONS}
    words = lambda col: df[col].str.split().str.len()  # noqa: E731
    deleted_neg = sum(sum(w in neg_norm for w in a.split()) - sum(w in neg_norm for w in b.split())
                      for a, b in zip(df["text_norm"], df["text_norm_stop_all"]))
    return {
        "dataset": name, "n": len(df), "n_pos": int(df.label.sum()), "n_neg": int((1 - df.label).sum()),
        "duplicates_removed": n_dup, "conflicting_label_duplicates_removed": n_conf,
        "empty_removed": n_empty,
        "words_mean_text_norm": words("text_norm").mean(), "words_median_text_norm": words("text_norm").median(),
        "words_total_text_norm": int(words("text_norm").sum()),
        "share_words_removed_stop_keepneg": 1 - words("text_norm_stop_keepneg").sum() / words("text_norm").sum(),
        "share_words_removed_stop_all": 1 - words("text_norm_stop_all").sum() / words("text_norm").sum(),
        "negation_words_deleted_by_original_pipeline": int(deleted_neg),
        "tweets_with_negation_deleted": int(sum(
            any(w in neg_norm for w in a.split()) and not any(w in neg_norm for w in b.split())
            for a, b in zip(df["text_norm"], df["text_norm_stop_all"]))),
        "empty_after_stop_all": int((df["text_norm_stop_all"].str.len() == 0).sum()),
    }


def main():
    summaries = []
    for name, loader in [("AJGT", load_ajgt)]:
        try:
            df = loader()
        except FileNotFoundError as e:
            print(f"skip {name}: {e}")
            continue
        df, n_dup, n_conf, n_empty = deduplicate(df)
        raw_cols = [c for c in df.columns if c not in ("text",)]
        df[["ID", "label", "text"] + [c for c in raw_cols if c not in ("ID", "label")]].to_csv(
            DATA_DIR / f"{name}_raw.csv", index=False, encoding="utf-8-sig")
        df = add_all_variants(df)
        df.to_csv(DATA_DIR / f"{name}_preprocessed.csv", index=False, encoding="utf-8-sig")
        make_splits(df).to_csv(DATA_DIR / f"splits_{name}.csv", index=False)
        summaries.append(summary_row(name, df, n_dup, n_conf, n_empty))
        print(name, len(df), "tweets written")
    pd.DataFrame(summaries).to_csv(DATA_DIR / "dataset_summary.csv", index=False)
    print(pd.DataFrame(summaries).T.to_string())


if __name__ == "__main__":
    main()
