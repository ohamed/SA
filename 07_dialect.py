"""MSA vs dialect composition of AJGT (requested by both reviewers).

Step 1 (this script): automatic pre-annotation with a dialect-identification model
(CAMeLBERT-Mix fine-tuned on MADAR-26: MSA + 25 Arab cities, incl. Amman and Salt).
Outputs (data/annotation/):
  {DS}_variety_auto.csv               automatic labels (do NOT show to the annotators)
  {DS}_variety_annotator_template.xlsx ID, text, empty column "variety"

Step 2 (manual): two native speakers each fill a copy of the template independently with one of
  MSA | Jordanian | Mixed | Other dialect
and save it as data/annotation/{DS}_annotator_1.xlsx and {DS}_annotator_2.xlsx.
08_analysis.py then computes Cohen's kappa, writes the disagreements to
{DS}_disagreements.xlsx; after the two annotators agree on those, save them (ID, variety) as
{DS}_adjudicated.xlsx and re-run 08_analysis.py to get the composition and per-variety results.

Usage:  python 07_dialect.py --dataset AJGT
"""
import argparse
import sys

import pandas as pd
import torch
from transformers import pipeline

sys.path.insert(0, ".")
from config import DATA_DIR, DIALECT_ID_MODEL  # noqa: E402
from src.common import load_dataset  # noqa: E402

JORDANIAN = {"AMM", "SAL", "AMMAN", "SALT"}
OTHER_LEVANT = {"BEI", "DAM", "ALE", "JER", "BEIRUT", "DAMASCUS", "ALEPPO", "JERUSALEM"}


def coarse(label):
    lab = label.upper()
    if lab == "MSA":
        return "MSA"
    if lab in JORDANIAN:
        return "Jordanian"
    if lab in OTHER_LEVANT:
        return "Other Levantine"
    return "Other dialect"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="AJGT")
    a = ap.parse_args()
    df = load_dataset(a.dataset)
    clf = pipeline("text-classification", model=DIALECT_ID_MODEL, top_k=None,
                   device=0 if torch.cuda.is_available() else -1)
    rows = []
    for i in range(0, len(df), 64):
        texts = df["text_clean"].iloc[i:i + 64].tolist()
        for out in clf(texts, truncation=True, max_length=128):
            out = sorted(out, key=lambda d: -d["score"])
            p = {}
            for d in out:
                p[coarse(d["label"])] = p.get(coarse(d["label"]), 0) + d["score"]
            rows.append({"auto_city_label": out[0]["label"], "auto_city_prob": out[0]["score"],
                         "auto_variety": coarse(out[0]["label"]), "p_MSA": p.get("MSA", 0),
                         "p_Jordanian": p.get("Jordanian", 0), "p_OtherLevantine": p.get("Other Levantine", 0),
                         "p_OtherDialect": p.get("Other dialect", 0)})
    out = pd.concat([df[["ID", "label", "text"]].reset_index(drop=True), pd.DataFrame(rows)], axis=1)
    d = DATA_DIR / "annotation"
    d.mkdir(exist_ok=True)
    out.to_csv(d / f"{a.dataset}_variety_auto.csv", index=False, encoding="utf-8-sig")
    tmpl = out[["ID", "text"]].copy()
    tmpl["variety"] = ""
    tmpl.to_excel(d / f"{a.dataset}_variety_annotator_template.xlsx", index=False)
    print("written to", d)
    print(out["auto_variety"].value_counts())


if __name__ == "__main__":
    main()
