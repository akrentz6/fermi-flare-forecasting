"""Simple baselines: logistic regression and random forest for 90-day flare onsets.

Run from the repo root:
    python src/models/train_simple_models.py

What it does, in order:
  1. Loads cleaned/forecast_90d_dataset.csv (one row per source per 3-day bin).
  2. Scores two dumb guesses ("never flares", "flares if flaring now").
  3. Time-based cross-validation on the training period: fit on the past, test on the
     next block, repeated three times. A 90-day gap is left between fit and test so the
     90-day target windows cannot overlap.
  4. Picks a decision threshold from the cross-validation predictions (maximising F2,
     which cares more about catching flares than about false alarms, as in the paper).
  5. Fits on all training rows and scores the test period (MJD >= 59910) twice:
       - known sources: every source was in training;
       - unseen sources: 74 sources are left out of training completely (the same 74
         that Alex's held-out runs use, if outputs/forecast-90d/.../experiment.json exists).
  6. Prints a table and saves it to outputs/simple_models/results.csv.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, brier_score_loss,
                             precision_score, recall_score, roc_auc_score)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "cleaned" / "forecast_90d_dataset.csv"
OUT = ROOT / "outputs" / "simple_models"
HELDOUT_JSON = ROOT / "outputs" / "forecast-90d" / "lightgbm" / "heldout" / "experiment.json"

TARGET = "target_flare_90d"
HORIZON = 90.0
SEED = 42

# Same causal features Alex's models use. Deliberately NOT included:
#   in_flare_now - it comes from flare events fitted on the full light curve in the test
#                  period, so it may contain information from the future.
#   flux_norm, flux, ts - raw columns that duplicate the engineered ones.
FEATURES = (
    ["log_flux_norm", "snr", "flux_ratio_15d_to_90d"]
    + [f"{kind}_{w}d" for w in (15, 30, 90)
       for kind in ("flux_norm_mean", "flux_norm_max", "flux_norm_std", "n_obs", "flux_trend")]
)


def make_models():
    """Both models use balanced class weights because flares are rare (about 14%)."""
    logistic = make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        LogisticRegression(class_weight="balanced", max_iter=1000, random_state=SEED),
    )
    forest = make_pipeline(
        SimpleImputer(strategy="median"),
        RandomForestClassifier(n_estimators=200, min_samples_leaf=20, n_jobs=-1,
                               class_weight="balanced_subsample", random_state=SEED),
    )
    return {"logistic_regression": logistic, "random_forest": forest}


def f2_threshold(y, prob):
    """Probability cut-off that maximises F2 (recall counts four times as much as precision)."""
    best_t, best_f = 0.5, -1.0
    for t in np.linspace(0.05, 0.95, 91):
        pred = prob >= t
        p = precision_score(y, pred, zero_division=0)
        r = recall_score(y, pred, zero_division=0)
        f2 = 5 * p * r / (4 * p + r) if (4 * p + r) > 0 else 0.0
        if f2 > best_f:
            best_t, best_f = t, f2
    return float(best_t)


def scores(y, prob, threshold):
    """All the numbers we report for one set of predictions."""
    pred = prob >= threshold
    return {
        "auc": roc_auc_score(y, prob),
        "avg_precision": average_precision_score(y, prob),
        "brier": brier_score_loss(y, prob),
        "recall": recall_score(y, pred, zero_division=0),
        "precision": precision_score(y, pred, zero_division=0),
        "accuracy": float((pred == y).mean()),
        "flare_rate": float(np.mean(y)),
    }


def baseline_rows(test, label):
    """Two dumb guesses to beat. 'Never flares' is right most of the time but catches nothing."""
    y = test[TARGET].to_numpy()
    never = np.zeros(len(y))
    persist = test["in_flare_now"].to_numpy(dtype=float)
    rows = []
    for name, prob in (("baseline_never_flares", never), ("baseline_flaring_now", persist)):
        s = scores(y, prob, 0.5)
        s["auc"] = roc_auc_score(y, prob) if prob.std() > 0 else 0.5
        s["avg_precision"] = average_precision_score(y, prob) if prob.std() > 0 else y.mean()
        rows.append({"test_set": label, "model": name, **s})
    return rows


def time_cv(train, make_model):
    """Expanding-window cross-validation: fit on the past, validate on the next block."""
    t0, t1 = train["time_MJD"].min(), train["time_MJD"].max()
    edges = np.linspace(t0, t1, 5)           # 4 equal blocks -> 3 folds
    folds, all_y, all_p = [], [], []
    for k in (1, 2, 3):
        val_start, val_end = edges[k], edges[k + 1] + (1e-6 if k == 3 else 0)
        fit = train[train["time_MJD"] < val_start - HORIZON]   # 90-day gap, no overlap
        val = train[(train["time_MJD"] >= val_start) & (train["time_MJD"] < val_end)]
        model = make_model().fit(fit[FEATURES], fit[TARGET])
        prob = model.predict_proba(val[FEATURES])[:, 1]
        folds.append({"fold": k, "auc": roc_auc_score(val[TARGET], prob),
                      "avg_precision": average_precision_score(val[TARGET], prob)})
        all_y.append(val[TARGET].to_numpy())
        all_p.append(prob)
    return pd.DataFrame(folds), np.concatenate(all_y), np.concatenate(all_p)


def heldout_sources(sources):
    """The 74 unseen sources Alex used, if his file exists; otherwise a fixed random 20%."""
    if HELDOUT_JSON.exists():
        names = json.loads(HELDOUT_JSON.read_text())["test_sources"]
        return set(names) & set(sources)
    rng = np.random.default_rng(SEED)
    return set(rng.choice(sorted(sources), size=len(sources) // 5, replace=False))


def main():
    data = pd.read_csv(DATA)
    train = data[data["split"] == "train"].reset_index(drop=True)
    test = data[data["split"] == "test"].reset_index(drop=True)
    print(f"{len(train):,} training rows, {len(test):,} test rows, {data.source.nunique()} sources")
    print(f"Flare rate: train {train[TARGET].mean():.1%}, test {test[TARGET].mean():.1%}\n")

    unseen = heldout_sources(data["source"].unique())
    seen_train = train[~train["source"].isin(unseen)]
    unseen_test = test[test["source"].isin(unseen)]
    print(f"{len(unseen)} unseen sources ({len(unseen_test):,} test rows)\n")

    rows = baseline_rows(test, "known_sources") + baseline_rows(unseen_test, "unseen_sources")
    cv_rows = []

    for name in make_models():
        print(f"--- {name} ---")
        factory = lambda n=name: make_models()[n]

        # 1) cross-validation on the training period, and a threshold from its predictions
        folds, y_oof, p_oof = time_cv(train, factory)
        threshold = f2_threshold(y_oof, p_oof)
        print(folds.round(3).to_string(index=False))
        print(f"threshold chosen from cross-validation: {threshold:.2f}")
        cv_rows.append({"model": name, "cv_auc_mean": folds.auc.mean(), "cv_auc_std": folds.auc.std(),
                        "cv_ap_mean": folds.avg_precision.mean(), "threshold": threshold})

        # 2) known sources: fit on all training rows, score the later test period
        model = factory().fit(train[FEATURES], train[TARGET])
        prob = model.predict_proba(test[FEATURES])[:, 1]
        rows.append({"test_set": "known_sources", "model": name,
                     **scores(test[TARGET].to_numpy(), prob, threshold)})

        # 3) unseen sources: the model never saw these sources in training
        model = factory().fit(seen_train[FEATURES], seen_train[TARGET])
        prob = model.predict_proba(unseen_test[FEATURES])[:, 1]
        rows.append({"test_set": "unseen_sources", "model": name,
                     **scores(unseen_test[TARGET].to_numpy(), prob, threshold)})
        print()

    results = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    results.to_csv(OUT / "results.csv", index=False)
    pd.DataFrame(cv_rows).to_csv(OUT / "cv_summary.csv", index=False)
    pd.set_option("display.width", 200)
    print(results.round(3).to_string(index=False))
    print(f"\nSaved to {OUT}")


if __name__ == "__main__":
    main()
