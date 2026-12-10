import argparse
from pathlib import Path

import pandas as pd

KEEP_COLUMNS = [
    "source", "time_MJD", "ts", "flux", "flux_error", "photon_index",
    "gap_days", "F_q", "flux_norm", "flux_error_norm", "is_imputed"
]

ap = argparse.ArgumentParser()
ap.add_argument("report")
ap.add_argument("--min-detections", type=int, default=300)
ap.add_argument("--train-end-mjd", type=float, default=59910.0)
ap.add_argument("--out", default="cleaned/cleaned_min300.csv")
a = ap.parse_args()

report_path = Path(a.report)
rep = pd.read_csv(report_path)
if "error" in rep.columns:
    rep = rep[rep["error"].isna()].copy()

# Count valid detections strictly in the training regime (< --train-end-mjd)
if "n_train_kept" not in rep.columns:
    n_train = []
    for s, has_fq in zip(rep["source"], rep["F_q"].notna()):
        if not has_fq:
            n_train.append(0)
            continue
        df_src = pd.read_csv(report_path.parent / f"{s}.csv", usecols=["time_MJD"])
        n_train.append(int((df_src["time_MJD"] < a.train_end_mjd).sum()))
    rep["n_train_kept"] = n_train

chosen = rep[(rep["n_train_kept"] >= a.min_detections) & rep["F_q"].notna()]

frames = []
for s in chosen["source"]:
    df = pd.read_csv(report_path.parent / f"{s}.csv")
    frames.append(df[[c for c in KEEP_COLUMNS if c in df.columns]])
combined = pd.concat(frames, ignore_index=True)

out = Path(a.out)
out.parent.mkdir(parents=True, exist_ok=True)
combined.to_csv(out, index=False, float_format="%.6g")
chosen.to_csv(out.parent / "selected_sources.csv", index=False)

mb = out.stat().st_size / 1e6
print(f"{len(chosen)} of {len(rep)} sources kept (n_train_kept >= {a.min_detections} before MJD {a.train_end_mjd})")
print(f"{len(combined)} rows written to {out} ({mb:.1f} MB)")