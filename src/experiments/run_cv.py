"""Five-fold cross-validation over unseen sources, using the team's LightGBM and harness.

Sources are shuffled once and split into five groups. Fold k removes group k from
training and tests on it, so across the five folds every source is tested once as unseen.

Usage (from the repo root), for fold in 0 1 2 3 4:
    python src/experiments/run_cv.py history 0 \
        --input-csv cleaned/forecast_90d_history.csv --output-dir outputs/experiments/cv
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "models"))
import train_climatology as tc
from train_lightgbm import fit_model

HISTORY = ["n_past_flares", "days_since_last_flare", "past_flares_per_year"]
N_FOLDS = 5

feature_set = sys.argv.pop(1)
fold = int(sys.argv.pop(1))


def fold_partition(d, seed):
    S, T, WINDOW = tc.S, tc.T, tc.WINDOW
    dev, test = d[d.split == "train"], d[d.split == "test"]
    sources = np.array(sorted(set(dev[S]) & set(test[S])))
    shuffled = sources[np.random.default_rng(2026).permutation(len(sources))]
    unseen = set(shuffled[fold::N_FOLDS])
    pool = dev[~dev[S].isin(unseen)]
    dates = np.sort(pool[T].unique())
    v1, v2, cal = dates[(np.array([.5, .65, .8]) * len(dates)).astype(int)]
    folds = [(pool[pool[T] + WINDOW < start], pool[(pool[T] >= start) & (pool[T] + WINDOW < end)])
             for start, end in ((v1, v2), (v2, cal))]
    fit = pool[pool[T] + WINDOW < cal]
    calibration = pool[pool[T] >= cal]
    evaluation = test[test[S].isin(unseen)]
    yield "heldout", folds, fit, calibration, evaluation


tc.partitions = fold_partition
extra = {"base": [], "history": HISTORY}[feature_set]
tc.run(f"lightgbm_{feature_set}_fold{fold}", tc.FEATURES + extra, fit_model)
