"""Show what has finished: tuning progress and number of saved test runs per model.

Usage: python 00_status.py
"""
import sys

import pandas as pd

sys.path.insert(0, ".")
from config import N_FOLDS, RESULTS_DIR, SEEDS  # noqa: E402

expected = len(SEEDS) * N_FOLDS
rows = []
for d in sorted((RESULTS_DIR / "preds").glob("*/*/*")):
    n = len(list(d.glob("seed*_fold*.csv")))
    rows.append({"dataset": d.parts[-3], "model": d.parts[-2], "variant": d.parts[-1],
                 "runs": f"{n}/{expected}", "status": "done" if n >= expected else "INCOMPLETE"})
for log in sorted((RESULTS_DIR / "tuning").glob("*/*/tuning_log.csv")):
    t = pd.read_csv(log)
    sel = (log.parent / "selected.json").exists()
    rows.append({"dataset": log.parts[-3], "model": log.parts[-2], "variant": "(tuning)",
                 "runs": f"{len(t)} config-folds", "status": "selected" if sel else "TUNING IN PROGRESS"})
if rows:
    print(pd.DataFrame(rows).to_string(index=False))
else:
    print("nothing finished yet")
