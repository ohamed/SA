"""Dialect marker words in AJGT (lower bound of the dialectal share).

The word list (141 words) was compiled by the authors. Each word is assigned to one region
(Egyptian, Gulf, Levantine) or treated as shared by several dialects. A tweet is tagged with the
region(s) of the markers it contains. Tweets without a marker can still be dialectal.
Output: results/tables/T_variety_lexicon_AJGT.csv and results/variety_lexicon_AJGT.csv (per tweet).
"""
import pandas as pd
from config import DATA_DIR, RESULTS_DIR
from src.prep import normalise_letters

W="""ابغى احنا اخد ادري اديش ازاي ازيك الحين اللي امتى انته انتو انتوا انتي انو ايش ايمتى ايه باين بدك بدكم بدكو بدنا بده بدها بدهم بدهن بدو بدي برضك برضه برضو بس بعدين بلاش تبون توه حدا حنا خلاص خلص دلوقتي ده دي رح زلم زلمه زي شلون شنو شو شوي شويه عالفاضي عاوز عاوزه عايز عايزه عشان علشان عم عنجد عيال فيش فين قديش كتير كثيير كدا كده كذه كمان كويس كويسه لسا لسه ليش ليه ماعندكم مافي مافيش مافيه مالكيش ماهو مب متل محد محدا مدري مش مشان معلش معليش معندكش مفيش ملوش منشان منيح منيحه منين مهو مهوب مهي مو موش نحنا هاد هادا هادي هاذ هاذا هاذي هاي هدا هداك هدول هدولا هدي هذاك هذول هذولي هسا هسه هلق هنن هيدا هيدي هيك هيكا والنبي وش ولاد وين ياخي يازم يبون يبي يخسو يدرون يقعد يلي""".split()
EGY=set("ازاي ازيك دلوقتي ده دي عاوز عاوزه عايز عايزه عشان علشان فين كدا كده كويس كويسه لسه ليه مافيش مالكيش معلش معندكش مفيش ملوش منين والنبي ايه برضه برضو برضك".split())
GULF=set("ابغى الحين تبون توه شلون شنو وش يبون يبي يدرون مب مدري ادري محد عيال حنا كذه مهوب يخسو".split())
LEV=set("اديش ايمتى انو بدك بدكم بدكو بدنا بده بدها بدهم بدهن بدو بدي حدا رح زلم زلمه شو عم عنجد فيش قديش كتير متل مشان منشان منيح منيحه هاد هادا هادي هاي هدا هداك هدول هدولا هدي هسا هسه هلق هنن هيدا هيدي هيك هيكا وين ليش لسا نحنا يلي ياخي يازم هاذ هاذا هاذي محدا".split())
SH=set(W)-EGY-GULF-LEV
N=lambda s:{normalise_letters(w) for w in s}
EGY,GULF,LEV,SH,ALL=N(EGY),N(GULF),N(LEV),N(SH),N(W)

df = pd.read_csv(DATA_DIR / "AJGT_preprocessed.csv", encoding="utf-8-sig")

def tag(t):
    w = set(str(t).split())
    g = [n for n, s in (("Egyptian", EGY), ("Gulf", GULF), ("Levantine", LEV)) if w & s]
    if not g:
        return "shared marker only" if w & SH else "no marker"
    return g[0] if len(g) == 1 else "multiple regions"

df["lexicon_variety"] = df.text_norm.map(tag)
df[["ID", "lexicon_variety"]].to_csv(RESULTS_DIR / "variety_lexicon_AJGT.csv", index=False)
t = df.lexicon_variety.value_counts().rename_axis("markers").reset_index(name="tweets")
t["pct"] = (100 * t.tweets / len(df)).round(1)
(RESULTS_DIR / "tables").mkdir(parents=True, exist_ok=True)
t.to_csv(RESULTS_DIR / "tables" / "T_variety_lexicon_AJGT.csv", index=False)
print(t.to_string(index=False))
print(f"tweets with at least one marker: {(df.lexicon_variety != 'no marker').mean():.1%}")

# ---- macro-F1 on tweets with and without dialect markers (needs the saved predictions) ----
from sklearn.metrics import f1_score  # noqa: E402

groups = {
    "with any marker": df.lexicon_variety != "no marker",
    "Levantine markers only": df.lexicon_variety == "Levantine",
    "no marker": df.lexicon_variety == "no marker",
}
rows = []
for mdir in sorted((RESULTS_DIR / "preds" / "AJGT").glob("*/main")):
    files = sorted(mdir.glob("seed*_fold*.csv"))
    if not files:
        continue
    p = pd.concat([pd.read_csv(f).assign(seed=f.name.split("_")[0]) for f in files])
    row = {"model": mdir.parent.name}
    for name, mask in groups.items():
        ids = set(df.ID[mask])
        per_seed = [100 * f1_score(g.y_true, g.y_pred, average="macro")
                    for _, g in p[p.ID.isin(ids)].groupby("seed")]
        row[f"n_{name}"] = len(ids)
        row[f"F1_{name}"] = f"{pd.Series(per_seed).mean():.2f} ± {pd.Series(per_seed).std():.2f}"
    rows.append(row)
if rows:
    pd.DataFrame(rows).to_csv(RESULTS_DIR / "tables" / "T_variety_lexicon_F1_AJGT.csv", index=False)
    print(pd.DataFrame(rows).to_string(index=False))

# ---- the 150-tweet sample labelled by one native speaker (D = dialectal, M = MSA) ----
from statsmodels.stats.proportion import proportion_confint  # noqa: E402

ann_file = DATA_DIR / "annotation" / "hand_check_150_TD_annotated.xlsx"
if ann_file.exists():
    ann = pd.read_excel(ann_file).set_index("ID")["human"].str.strip().str.upper()
    ann = ann[ann.isin(["D", "M"])]
    rows = []
    for v, name in (("D", "dialectal"), ("M", "MSA")):
        k = int((ann == v).sum())
        lo, hi = proportion_confint(k, len(ann), alpha=0.05, method="wilson")
        rows.append({"variety": name, "n": k, "pct": round(100 * k / len(ann), 1),
                     "ci95_low": round(100 * lo, 1), "ci95_high": round(100 * hi, 1)})
    lexv = df.set_index("ID").lexicon_variety.loc[ann.index] != "no marker"
    lab = df.set_index("ID").label.loc[ann.index]
    extra = pd.DataFrame([
        {"variety": "marker-list sensitivity (dialectal tweets with a marker)",
         "n": int((lexv & (ann == "D")).sum()), "pct": round(100 * (lexv & (ann == "D")).sum() / (ann == "D").sum(), 1)},
        {"variety": "marker-list specificity (MSA tweets without a marker)",
         "n": int((~lexv & (ann == "M")).sum()), "pct": round(100 * (~lexv & (ann == "M")).sum() / (ann == "M").sum(), 1)},
        {"variety": "negative tweets among dialectal", "n": int(((ann == "D") & (lab == 0)).sum())},
        {"variety": "positive tweets among MSA", "n": int(((ann == "M") & (lab == 1)).sum())},
    ])
    pd.concat([pd.DataFrame(rows), extra]).to_csv(RESULTS_DIR / "tables" / "T_variety_sample_AJGT.csv", index=False)
    print(pd.concat([pd.DataFrame(rows), extra]).to_string(index=False))
    # accuracy of every model on the annotated dialectal and MSA tweets (pooled per seed)
    from sklearn.metrics import accuracy_score  # noqa: E402
    acc_rows = []
    for mdir in sorted((RESULTS_DIR / "preds" / "AJGT").glob("*/main")):
        files = sorted(mdir.glob("seed*_fold*.csv"))
        if not files:
            continue
        p = pd.concat([pd.read_csv(f).assign(seed=f.name.split("_")[0]) for f in files])
        p = p[p.ID.isin(ann.index)].assign(v=lambda x: x.ID.map(ann))
        row = {"model": mdir.parent.name}
        for v, name in (("D", "dialectal"), ("M", "MSA")):
            a = [100 * accuracy_score(g.y_true, g.y_pred) for _, g in p[p.v == v].groupby("seed")]
            row[f"accuracy_{name}"] = round(pd.Series(a).mean(), 1)
        acc_rows.append(row)
    pd.DataFrame(acc_rows).to_csv(RESULTS_DIR / "tables" / "T_variety_sample_accuracy_AJGT.csv", index=False)
