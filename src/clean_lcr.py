"""Clean and normalise raw LCR light curves.

Steps (following arXiv 2605.07680, Shah & Akbar):
  1. parse raw JSON -> tidy table
  2. quality cuts: TS >= 4, flux > 0, finite flux error, flux <= 1e-4,
     (extra) MINUIT convergence == 0
  3. impute in the gaps
  4. per-source normalisation by quiescent flux F_q = median of the lowest
     30% of TRAINING-period fluxes (only data before --train-end-mjd)

Usage:
  python src/clean_lcr.py data/raw data/processed --train-end-mjd 59910
  python src/clean_lcr.py data/raw --inspect     # print JSON structure

Parsing follows NASA's download.py: each field is a list of
[time_MET, value] pairs (3-element entries use (v[2]-v[1])/2) and
MJD = 51910 + 7.428703703703703e-4 + MET/86400.
Not yet tested on real LCR files: run --inspect on one first.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

FLUX_CAP = 1e-4        # ph cm^-2 s^-1, outlier cap used in the paper
TS_MIN = 4.0 # Minimal test statistic (Would leave like it is)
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


def clean_and_impute(df, train_end_mjd, keep_nonconverged=False):
    """Drop invalid detections; impute only true low-TS non-detections (ts < TS_MIN)."""
    for col in ("ts", "flux", "flux_error"):
        if col not in df:
            df[col] = np.nan
    n0 = len(df)
    reasons = {"n_raw": n0}

    # 1. Hard drops: outliers, failed fits, missing TS, or corrupted high-TS rows
    keep = df["flux"].isna() | df["flux"].le(FLUX_CAP)
    reasons["flux_above_cap"] = int((~keep).sum())

    if not keep_nonconverged and "fit_convergence" in df:
        conv = df["fit_convergence"].fillna(0).eq(0)
        reasons["fit_not_converged"] = int((keep & ~conv).sum())
        keep &= conv

    has_ts = np.isfinite(df["ts"])
    reasons["missing_ts"] = int((keep & ~has_ts).sum())
    keep &= has_ts

    is_detection = df["ts"].ge(TS_MIN)
    valid_det_values = (
        df["flux"].gt(0)
        & df["flux_error"].gt(0)
        & np.isfinite(df["flux"])
        & np.isfinite(df["flux_error"])
    )
    corrupted_det = is_detection & ~valid_det_values
    reasons["corrupted_detection"] = int((keep & corrupted_det).sum())
    keep &= ~corrupted_det

    df = df[keep].copy().reset_index(drop=True)

    # 2. Compute minimum valid flux from training-period detections (ts >= TS_MIN)
    is_valid = df["ts"].ge(TS_MIN)
    train_valid_flux = df.loc[is_valid & (df["time_MJD"] < train_end_mjd), "flux"]
    if train_valid_flux.empty:
        train_valid_flux = df.loc[is_valid, "flux"]

    min_flux = float(train_valid_flux.min()) if not train_valid_flux.empty else np.nan
    fill_val = 0.5 * min_flux

    # 3. Impute ONLY where test statistic is too small (ts < TS_MIN)
    low_ts = ~is_valid
    df["is_imputed"] = low_ts
    df.loc[low_ts, "flux"] = fill_val
    df.loc[low_ts, "flux_error"] = fill_val

    reasons.update(
        n_kept=len(df),
        n_imputed=int(low_ts.sum()),
        min_valid_flux=min_flux,
        imputed_flux_val=fill_val,
    )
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

    clean, reasons = clean_and_impute(df, train_end_mjd, keep_nonconverged)
    clean.insert(0, "source", source)
    clean["gap_days"] = clean["time_MJD"].diff()

    fq = quiescent_flux(clean, train_end_mjd)
    clean["F_q"] = fq
    clean["flux_norm"] = clean["flux"] / fq
    clean["flux_error_norm"] = clean["flux_error"] / fq

    reasons.update(
        source=source,
        F_q=fq,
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