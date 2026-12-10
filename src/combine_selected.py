import argparse
from math import isfinite
from pathlib import Path

import pandas as pd

KEEP_COLUMNS = [
    "source", "time_MJD", "ts", "flux", "flux_error", "photon_index",
    "gap_days", "F_q", "flux_norm", "flux_error_norm"
]

ap = argparse.ArgumentParser()
ap.add_argument("report")
ap.add_argument("--min-detections", type=int, default=300)
ap.add_argument("--train-end-mjd", type=float, help="require this cutoff in the cleaning report")
ap.add_argument("--out", default="cleaned/cleaned_min300.csv")
a = ap.parse_args()

report_path = Path(a.report)
rep = pd.read_csv(report_path, float_precision="round_trip")
if "error" in rep.columns:
    rep = rep[rep["error"].isna()].copy()

if rep.empty:
    ap.error(f"no successfully cleaned sources in {report_path}")
required = {"source", "n_train_kept", "F_q", "train_end_mjd"}
if missing := required.difference(rep.columns):
    ap.error(f"{report_path} lacks {', '.join(sorted(missing))}; run clean_lcr.py again")
cutoffs = pd.to_numeric(rep["train_end_mjd"], errors="coerce").unique()
if len(cutoffs) != 1 or not isfinite(cutoffs[0]):
    ap.error(f"{report_path} must specify one finite training cutoff; run clean_lcr.py again")
cutoff = cutoffs[0]
if a.train_end_mjd is not None and not isfinite(a.train_end_mjd):
    ap.error("--train-end-mjd must be finite")
if a.train_end_mjd is not None and a.train_end_mjd != cutoff:
    ap.error(f"report cutoff is {cutoff:g}; rerun clean_lcr.py with --train-end-mjd {a.train_end_mjd:g}")

chosen = rep[(rep["n_train_kept"] >= a.min_detections) & rep["F_q"].notna()]
if chosen.empty:
    ap.error(f"no sources met the minimum of {a.min_detections} detections before MJD {cutoff:g}")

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
print(f"{len(chosen)} of {len(rep)} sources kept (n_train_kept >= {a.min_detections} before MJD {cutoff:g})")
print(f"{len(combined)} rows written to {out} ({mb:.1f} MB)")