"""Combine model predictions, add two averaged ('ensemble') models, and score everything.

Writes results/all_predictions_<split>.csv and results/results_table.csv.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

repo = Path(sys.argv[1])
exp = Path(sys.argv[2])
res = exp / "results"
res.mkdir(exist_ok=True)

SOURCES = {  # label: (directory, column)
    "LightGBM": (exp / "out/lightgbm_base", "lightgbm_base"),
    "LightGBM + flare history": (exp / "out/lightgbm_history", "lightgbm_history"),
    "Hazard": (exp / "out/discrete_hazard_base", "discrete_hazard_base"),
    "Hazard + flare history": (exp / "out/discrete_hazard_history", "discrete_hazard_history"),
    "TCN": (repo / "outputs/forecast-90d/tcn", "tcn"),
}
KEY = ["source", "time_MJD", "target_flare_90d"]
rows = []
for split in ("known", "heldout"):
    merged = None
    alerts = {}
    for label, (d, col) in SOURCES.items():
        p = pd.read_csv(d / split / "predictions.csv", dtype={"source": str})
        keep = KEY + [col] + (["climatology"] if merged is None else [])
        p = p[keep].rename(columns={col: label, "climatology": "Climatology"})
        merged = p if merged is None else merged.merge(p, on=KEY, how="inner", validate="1:1")
        m = json.loads((d / split / "metrics.json").read_text())[col]["alerts"].get("test", {})
        alerts[label] = m
    merged["Average (current)"] = merged[["LightGBM", "Hazard", "TCN"]].mean(axis=1)
    merged["Average (+ flare history)"] = merged[["LightGBM + flare history", "Hazard + flare history", "TCN"]].mean(axis=1)
    merged.to_csv(res / f"all_predictions_{split}.csv", index=False)

    y = merged["target_flare_90d"].to_numpy()
    ref = merged["Climatology"].to_numpy()
    groups = merged.groupby("source").indices
    keys = list(groups)
    rng = np.random.default_rng(42)
    draws = rng.integers(len(keys), size=(2000, len(keys)))
    for label in ["Climatology", *SOURCES, "Average (current)", "Average (+ flare history)"]:
        q = merged[label].to_numpy()
        lm, lr = (y - q) ** 2, (y - ref) ** 2
        sm = np.array([lm[groups[k]].sum() for k in keys])
        sr = np.array([lr[groups[k]].sum() for k in keys])
        bss_draws = 1 - sm[draws].sum(1) / sr[draws].sum(1)
        top = y[q >= np.quantile(q, 0.9)].mean()
        a = alerts.get(label, {})
        rows.append({
            "test_set": "known sources" if split == "known" else "unseen sources",
            "model": label,
            "brier": lm.mean(),
            "brier_skill": 1 - lm.mean() / lr.mean(),
            "bss_ci_low": np.quantile(bss_draws, .025) if label != "Climatology" else np.nan,
            "bss_ci_high": np.quantile(bss_draws, .975) if label != "Climatology" else np.nan,
            "roc_auc": roc_auc_score(y, q) if np.unique(q).size > 1 else 0.5,
            "pr_auc": average_precision_score(y, q),
            "top10_flare_rate": top,
            "onsets_warned": a.get("distinct_onsets_warned"),
            "eligible_onsets": a.get("eligible_onsets"),
            "false_alerts_per_source_year": a.get("false_alerts_per_source_year"),
            "median_lead_days": float(np.median(a["lead_days"])) if a.get("lead_days") else None,
            "rows": len(y), "sources": len(keys), "base_rate": y.mean(),
        })

table = pd.DataFrame(rows)
table.to_csv(res / "results_table.csv", index=False)
pd.set_option("display.width", 250)
print(table.drop(columns=["rows", "base_rate"]).round(3).to_string(index=False))
