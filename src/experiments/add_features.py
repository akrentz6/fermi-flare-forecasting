"""Add photon-index and past-flare features to the 90-day forecast dataset.

All features use only information at or before each row's time t.
Past-flare features count only flares that had already ENDED before t,
so a flare still in progress (whose boundaries need future data) is not used.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

repo = Path(sys.argv[1])
out = Path(sys.argv[2])

d = pd.read_csv(repo / "cleaned/forecast_90d_dataset.csv", dtype={"source": str})
ev = pd.read_csv(repo / "cleaned/flares/events_bayesian-blocks.csv", dtype={"source": str})
ev_by_src = {s: g for s, g in ev.groupby("source")}

frames = []
for src, g in d.groupby("source", sort=False):
    g = g.sort_values("time_MJD").copy()
    t = g["time_MJD"].to_numpy(float)
    pi = g["photon_index"].to_numpy(float)

    # --- 1. Photon index (spectral shape). Lower index = harder spectrum.
    for win in (30, 90):
        left = np.searchsorted(t, t - win, side="left")
        cs = np.r_[0, np.nancumsum(pi)]
        cnt = np.r_[0, np.cumsum(~np.isnan(pi))]
        idx = np.arange(1, len(t) + 1)
        n = cnt[idx] - cnt[left]
        g[f"photon_index_mean_{win}d"] = np.where(n > 0, (cs[idx] - cs[left]) / np.maximum(n, 1), np.nan)
    # Positive = spectrum has hardened recently compared with the last 90 days.
    g["photon_index_hardening"] = g["photon_index_mean_90d"] - g["photon_index_mean_30d"]

    # --- 2. Past flare history (only flares that finished before t).
    e = ev_by_src.get(src)
    if e is None or e.empty:
        g["n_past_flares"] = 0
        g["days_since_last_flare"] = np.nan
    else:
        ends = np.sort(e["end_MJD"].to_numpy(float))
        k = np.searchsorted(ends, t, side="left")   # flares with end < t
        g["n_past_flares"] = k
        last = np.where(k > 0, ends[np.maximum(k - 1, 0)], np.nan)
        g["days_since_last_flare"] = t - last
    span_years = np.maximum((t - t[0]) / 365.25, 0.5)
    g["past_flares_per_year"] = g["n_past_flares"] / span_years
    frames.append(g)

new = pd.concat(frames, ignore_index=True)
out.parent.mkdir(parents=True, exist_ok=True)
new.to_csv(out, index=False, float_format="%.6g")
print(f"Saved {len(new):,} rows to {out}")
