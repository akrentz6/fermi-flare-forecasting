"""Placebo check: shift each source's training labels in time, then retrain.

If the model's skill comes from real links between the light curve and future flares,
breaking those links should drop its skill to about zero. Test labels stay real.

Usage (from the repo root):
    python src/experiments/placebo_check.py \
        cleaned/forecast_90d_history.csv cleaned/forecast_90d_placebo.csv
    python src/experiments/run_lightgbm_history.py base \
        --input-csv cleaned/forecast_90d_placebo.csv --output-dir outputs/placebo
"""
import sys

import numpy as np
import pandas as pd

data = pd.read_csv(sys.argv[1], dtype={"source": str}).sort_values(["source", "time_MJD"])
rng = np.random.default_rng(7)
train = data["split"] == "train"
for source, rows in data[train].groupby("source").groups.items():
    labels = data.loc[rows, "target_flare_90d"].to_numpy()
    if len(labels) > 60:
        shift = rng.integers(len(labels) // 4, 3 * len(labels) // 4)
        data.loc[rows, "target_flare_90d"] = np.roll(labels, shift)
data.to_csv(sys.argv[2], index=False)
print(f"Wrote placebo dataset to {sys.argv[2]}")
