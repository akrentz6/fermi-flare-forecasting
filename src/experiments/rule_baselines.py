"""Compare LightGBM with two simple rules, on known sources and on unseen sources (5-fold CV).

Rule A, "recently bright": the source went above 3x its normal flux in the last 30 days.
Rule B, "recent flare": a flare (leakage-free dates) ended in the last 180 days.
A rule's probability is the training flare rate when the rule is on, or when it is off.

Usage (from the repo root), after run_lightgbm_history.py and run_cv.py:
    python src/experiments/rule_baselines.py cleaned/forecast_90d_history.csv outputs/experiments
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

KEY = ["source", "time_MJD"]
Y = "target_flare_90d"
MODELS = ["lightgbm_base", "lightgbm_history"]
RULES = ["rule_A_recently_bright", "rule_B_recent_flare"]


def add_rules(data):
    data[RULES[0]] = (data["flux_norm_max_30d"] > 3).astype(int)
    data[RULES[1]] = (data["days_since_last_flare"] <= 180).astype(int)


def rule_probability(train, rows, rule):
    rate = train.groupby(rule)[Y].mean()
    return rows[rule].map(rate)


def scores(frame, columns, label):
    y, ref = frame[Y].to_numpy(), frame["climatology"].to_numpy()
    sources, index = np.unique(frame["source"], return_inverse=True)
    draws = np.random.default_rng(0).integers(len(sources), size=(2000, len(sources)))
    ref_by_source = np.bincount(index, weights=(y - ref) ** 2)
    rows = []
    for col in columns:
        q = frame[col].to_numpy()
        by_source = np.bincount(index, weights=(y - q) ** 2)
        boot = 1 - by_source[draws].sum(1) / ref_by_source[draws].sum(1)
        rows.append({"test_set": label, "model": col,
                     "brier_skill": 1 - by_source.sum() / ref_by_source.sum(),
                     "ci_low": np.quantile(boot, 0.025), "ci_high": np.quantile(boot, 0.975),
                     "auc": roc_auc_score(y, q)})
    return rows


def load_predictions(paths):
    frame = None
    for model, path in paths.items():
        p = pd.read_csv(path, dtype={"source": str})
        p = p.rename(columns={p.columns[-1]: model})
        frame = p if frame is None else frame.merge(p[KEY + [model]], on=KEY, validate="1:1")
    return frame


def main():
    data = pd.read_csv(sys.argv[1], dtype={"source": str})
    runs = Path(sys.argv[2])
    add_rules(data)
    train = data[data["split"] == "train"]
    results = []

    known = load_predictions({m: runs / m / "known/predictions.csv" for m in MODELS})
    known = known.merge(data[KEY + RULES], on=KEY, validate="1:1")
    for rule in RULES:
        known[rule] = rule_probability(train, known, rule)
    results += scores(known, MODELS + RULES, "known sources")

    folds = []
    for k in range(5):
        fold = load_predictions({m: runs / "cv" / f"{m}_fold{k}" / "heldout/predictions.csv"
                                 for m in MODELS})
        fold = fold.merge(data[KEY + RULES], on=KEY, validate="1:1")
        seen_train = train[~train["source"].isin(fold["source"])]
        for rule in RULES:
            fold[rule] = rule_probability(seen_train, fold, rule)
        folds.append(fold)
    results += scores(pd.concat(folds), MODELS + RULES, "unseen sources (5-fold CV)")

    table = pd.DataFrame(results)
    table.to_csv(runs / "rule_baselines.csv", index=False)
    print(table.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
