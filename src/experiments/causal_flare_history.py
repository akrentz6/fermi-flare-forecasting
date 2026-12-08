"""Leakage-free flare-history features.

For each source, flares are re-detected every STEP days using only the observations
before that date, with the team's own Bayesian Blocks fit and flare rules. A forecast
made at time t only sees flares that had already ended before the latest refit date.

Usage (from the repo root):
    python src/experiments/causal_flare_history.py \
        cleaned/forecast_90d_dataset.csv cleaned/forecast_90d_history.csv
"""
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from classify_flares import coverage, flare_events, threshold
from segment_light_curves import read_observations, segment

STEP = 15.0
QUANTILE, QUIET, SIGMA = 0.70, 0.40, 3.0
MIN_DAYS, MERGE_DAYS, GAP_DAYS = 9.0, 9.0, 9.0
TOL = 1e-6


class BlocksSettings:
    p0 = 0.05


def ended_flares(time, flux, error, cutoff):
    """End dates of flares found using only observations before `cutoff`."""
    before = time < cutoff
    t, f, e = time[before], flux[before], error[before]
    if len(t) < 2:
        return np.empty(0)
    blocks = segment("bayesian-blocks", t, f, e, BlocksSettings)
    lines = np.array([(b[0], b[1], b[4], 0.0) for b in blocks])
    level = threshold(np.sort(f), QUANTILE, QUIET, SIGMA)
    covered = coverage(t, -np.inf, cutoff, GAP_DAYS)
    events = flare_events(lines, level, covered, MIN_DAYS, MERGE_DAYS)
    data_edge = covered[-1][1] if covered else -np.inf
    return np.sort([end for _, end in events if end < data_edge - TOL])


def source_features(item):
    source, obs, times = item
    time, flux, error = obs[["time_MJD", "flux", "flux_error"]].to_numpy(float).T
    refit = time[0] + STEP * np.floor((times - time[0]) / STEP)
    n_past = np.zeros(len(times))
    since_last = np.full(len(times), np.nan)
    for cutoff in np.unique(refit):
        ends = ended_flares(time, flux, error, cutoff)
        rows = refit == cutoff
        if ends.size:
            n_past[rows] = ends.size
            since_last[rows] = times[rows] - ends[-1]
    years = np.maximum((times - times.min()) / 365.25, 0.5)
    return pd.DataFrame({"source": source, "time_MJD": times, "n_past_flares": n_past,
                         "days_since_last_flare": since_last,
                         "past_flares_per_year": n_past / years})


def main():
    dataset_csv, out_csv = sys.argv[1], sys.argv[2]
    data = pd.read_csv(dataset_csv, dtype={"source": str})
    obs = read_observations("cleaned/cleaned_min300.csv").sort_values(["source", "time_MJD"])
    obs_by_source = dict(tuple(obs.groupby("source", sort=False)))
    items = [(s, obs_by_source[s], np.sort(g["time_MJD"].to_numpy(float)))
             for s, g in data.groupby("source", sort=False)]
    with Pool() as pool:
        features = pd.concat(pool.map(source_features, items), ignore_index=True)
    data = data.merge(features, on=["source", "time_MJD"], how="left", validate="1:1")
    data.to_csv(out_csv, index=False)
    print(f"Wrote {len(data):,} rows with flare-history features to {out_csv}")


if __name__ == "__main__":
    main()
