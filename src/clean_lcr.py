"""Clean and normalise raw LCR light curves.

Steps (following arXiv 2605.07680, Shah & Akbar):
  1. parse raw JSON -> tidy table
  2. quality cuts: TS >= 4, flux > 0, flux_error > 0, finite flux/error/TS,
     flux <= 1e-4, (extra) MINUIT convergence == 0 (no imputation)
  3. per-source normalisation by quiescent flux F_q = median of the lowest
     30% of TRAINING-period fluxes (only data before --train-end-mjd)

Usage:
  python src/clean_lcr.py data/raw data/processed --train-end-mjd 59910
  python src/clean_lcr.py data/raw --inspect     # print JSON structure

Parsing follows NASA's download.py: each field is a list of
[time_MET, value] pairs (3-element entries use (v[2]-v[1])/2) and
MJD = 51910 + 7.428703703703703e-4 + MET/86400.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

FLUX_CAP = 1e-4        # ph cm^-2 s^-1, outlier cap used in the paper
TS_MIN = 4.0           # Minimal test statistic
QUIESCENT_FRAC = 0.30  # lowest 30% of training fluxes
MIN_TRAIN_POINTS = 30


def met_to_mjd(met):
    return 51910 + 7.428703703703703e-4 + np.asarray(met, dtype=float) / 86400.0


def parse_raw(path):
    raw = json.loads(Path(path).read_text())
    rows = {}
    for key, entries in raw.items():
        key = "fit_convergence" if key == "fit_convergance" else key
        if not isinstance(entries, list):
            continue
        for e in entries:
            if isinstance(e, list) and len(e) >= 2:
                met = e[0]
                val = e[1] if len(e) == 2 else (e[2] - e[1]) / 2
                rows.setdefault(met, {})[key] = val
    if not rows:
        raise ValueError(f"{path}: no [time, value] entries found; run --inspect")
    df = pd.DataFrame.from_dict(rows, orient="index")
    df.index.name = "time_MET"
    df = df.reset_index().sort_values("time_MET").reset_index(drop=True)
    df["time_MJD"] = met_to_mjd(df["time_MET"])
    return df


def clean_detections(df, keep_nonconverged=False):
    """Keep only valid, converged detections with TS >= TS_MIN; drop everything else."""
    for col in ("ts", "flux", "flux_error"):
        if col not in df:
            df[col] = np.nan
    n0 = len(df)
    reasons = {"n_raw": n0}

    # 1. Drop non-converged MINUIT fits
    keep = pd.Series(True, index=df.index)
    if not keep_nonconverged and "fit_convergence" in df:
        conv = df["fit_convergence"].fillna(0).eq(0)
        reasons["fit_not_converged"] = int((keep & ~conv).sum())
        keep &= conv

    # 2. Drop missing/non-finite TS or non-detections (TS < 4)
    has_ts = np.isfinite(df["ts"])
    reasons["missing_ts"] = int((keep & ~has_ts).sum())
    keep &= has_ts

    above_ts = df["ts"].ge(TS_MIN)
    reasons["low_ts"] = int((keep & ~above_ts).sum())
    keep &= above_ts

    # 3. Drop corrupted flux / flux_error values (non-finite or non-positive)
    valid_values = (
        np.isfinite(df["flux"])
        & np.isfinite(df["flux_error"])
        & df["flux"].gt(0)
        & df["flux_error"].gt(0)
    )
    reasons["corrupted_values"] = int((keep & ~valid_values).sum())
    keep &= valid_values

    # 4. Drop extreme flux outliers above FLUX_CAP
    below_cap = df["flux"].le(FLUX_CAP)
    reasons["flux_above_cap"] = int((keep & ~below_cap).sum())
    keep &= below_cap

    df = df[keep].copy().reset_index(drop=True)
    reasons["n_kept"] = len(df)
    return df, reasons


def quiescent_flux(df, train_end_mjd):
    train = df.loc[df["time_MJD"] < train_end_mjd, "flux"].sort_values()
    if len(train) < MIN_TRAIN_POINTS:
        return np.nan
    n_low = max(1, int(np.floor(QUIESCENT_FRAC * len(train))))
    return float(train.iloc[:n_low].median())


def process_source(path, train_end_mjd, keep_nonconverged=False):
    source = Path(path).stem.rsplit("_", 4)[0]
    df = parse_raw(path)
    raw_min_gap = float(df["time_MJD"].diff().min())

    clean, reasons = clean_detections(df, keep_nonconverged)
    clean.insert(0, "source", source)
    clean["gap_days"] = clean["time_MJD"].diff()

    fq = quiescent_flux(clean, train_end_mjd)
    clean["F_q"] = fq
    clean["flux_norm"] = clean["flux"] / fq
    clean["flux_error_norm"] = clean["flux_error"] / fq

    reasons.update(
        source=source,
        F_q=fq,
        n_train_kept=int((clean["time_MJD"] < train_end_mjd).sum()),
        raw_min_gap_days=raw_min_gap,
        median_gap_days=float(clean["gap_days"].median()),
    )
    return clean, reasons


def inspect(path):
    raw = json.loads(Path(path).read_text())
    print(f"{path}: top-level type {type(raw).__name__}")
    for k, v in (raw.items() if isinstance(raw, dict) else []):
        sample = v[:2] if isinstance(v, list) else v
        n = len(v) if isinstance(v, list) else "-"
        print(f"  {k}: n={n}, sample={sample}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("raw_dir")
    ap.add_argument("out_dir", nargs="?", default="data/processed")
    ap.add_argument("--train-end-mjd", type=float, default=59910.0,
                    help="agree this cut with your teammate before normalising")
    ap.add_argument("--keep-nonconverged", action="store_true")
    ap.add_argument("--inspect", action="store_true")
    a = ap.parse_args()

    files = sorted(Path(a.raw_dir).glob("*.json"))
    if a.inspect:
        inspect(files[0])
        return

    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    report = []
    for f in files:
        try:
            clean, reasons = process_source(f, a.train_end_mjd, a.keep_nonconverged)
        except Exception as e:
            report.append({"source": f.name, "error": str(e)})
            print(f"SKIP {f.name}: {e}")
            continue
        clean.to_csv(out / f"{reasons['source']}.csv", index=False)
        report.append(reasons)
    pd.DataFrame(report).to_csv(out / "quality_report.csv", index=False)
    print(f"{len(report)} sources processed; report in {out / 'quality_report.csv'}")


if __name__ == "__main__":
    main()