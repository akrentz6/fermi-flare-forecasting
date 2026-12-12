import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import average_precision_score
from sklearn.model_selection import ParameterGrid

if __package__:
    from .forecast_targets import WATCH_DAYS
    from .train_climatology import HISTORY_FEATURES, Y, brier, run
else:
    from forecast_targets import WATCH_DAYS
    from train_climatology import HISTORY_FEATURES, Y, brier, run

XGBOOST_HISTORY_FEATURES = (*HISTORY_FEATURES, "flare_duty_cycle_180d", "flare_duty_cycle_365d")
FEATURES = [
    # Core point-in-time & short-window features
    "flux_error_norm",
    "log_flux_norm",
    "flux_norm_mean_15d",
    "flux_norm_max_15d",
    "flux_norm_min_15d",
    "n_obs_15d",
    # Noise-suppressed weighted linear slopes & curvature
    "ivw_slope_15d",
    "ivw_slope_30d",
    "ivw_curvature_30d",
    # Medium & long-window envelopes
    "flux_norm_max_30d",
    "flux_norm_std_30d",
    "n_obs_30d",
    "max_gap_30d",
    "inv_var_mean_30d",
    "flux_norm_mean_90d",
    "flux_norm_max_90d",
    "flux_norm_std_90d",
    "n_obs_90d",
    "time_since_window_max_90d",
    "flux_norm_mean_365d",
    "flux_norm_max_365d",
    "flux_norm_std_365d",
    "n_obs_365d",
    "flux_trend_365d",
    # Multi-scale ratios & cadence
    "flux_ratio_30d_to_365d",
    "flux_ratio_90d_to_365d",
    "peak_ratio_15d_to_90d",
    "log_flux_diff_15d",
    "cadence_ratio_15d_to_90d",
    # Detection evidence per calendar bin
    "detection_fraction_9d",
    "detection_fraction_30d",
    "detection_strength_30d",
    "relative_detection_strength_30d",
    "flux_excess_30d",
    # Source-relative calibration & interaction terms
    "expanding_q70_ratio",
    "expanding_zscore",
    "z_flux_90d",
    "z_flux_365d",
    "elevated_and_rising",
    "elevated_and_accelerating",
    # Continuous-time EWM features
    "ewm_flux_7d",
    "ewm_std_7d",
    "ewm_neff_7d",
    "ewm_z_7d",
    "ewm_flux_21d",
    "ewm_std_21d",
    "ewm_neff_21d",
    "ewm_z_21d",
    "ewm_flux_60d",
    "ewm_std_60d",
    "ewm_neff_60d",
    "ewm_z_60d",
    "ewm_ratio_7d_to_21d",
    "ewm_ratio_7d_to_60d",
    "ewm_ratio_21d_to_60d",
    "ewm_macd_7d_60d",
    "ewm_macd_21d_60d",
    "ewm_signal_accel",
    "ewm7d_ratio_to_q70_365d",
    "ewm_elevated_and_rising",
]


def xgboost_spec(seed=42, jobs=1, trees=220, soft_target=False):
    try:
        from xgboost import XGBClassifier, XGBRegressor
    except (ImportError, OSError) as exc:
        raise ValueError(f"Install xgboost and its runtime to use XGBoost: {exc}") from exc
    model = XGBRegressor if soft_target else XGBClassifier
    estimator = model(
        objective="reg:logistic" if soft_target else "binary:logistic",
        eval_metric="logloss" if soft_target else "aucpr",
        tree_method="hist",
        n_estimators=trees,
        subsample=0.8,
        colsample_bytree=0.75,
        reg_lambda=15.0,
        reg_alpha=2.0,
        random_state=seed,
        n_jobs=jobs,
    )
    grid = {"max_depth": [2, 3], "learning_rate": [0.03, 0.06], "min_child_weight": [30, 60]}
    return estimator, grid


def _quiescent_slice(frame: pd.DataFrame, quiescent_only: bool) -> pd.DataFrame:
    if quiescent_only and "in_flare_now" in frame.columns:
        sub = frame[frame["in_flare_now"] == 0]
        if not sub.empty and sub[Y].nunique() == 2:
            return sub
    return frame


def fit_model(data, folds, fit, delays, args, dest, features):
    trigger = args.task == "trigger"
    estimator, grid = xgboost_spec(args.seed, jobs=2, trees=12 if args.smoke else 220, soft_target=trigger)
    candidates = list(ParameterGrid(grid))
    if args.smoke:
        candidates = candidates[:1]

    quiescent_only = args.task == "onset"

    def train(model, rows, timing):
        rows = _quiescent_slice(rows, quiescent_only)
        if not trigger:
            return model.fit(rows[features], rows[Y])
        # Borrow strength from qualifying onsets across the existing 90-day purge.
        # Estimate the 45-day fraction inside this fit only.
        within_90 = timing.loc[rows.index] <= WATCH_DAYS
        weight = np.where(rows.in_flare_now == 1, 0.25, 1.0) if "in_flare_now" in rows else np.ones(len(rows))
        fraction = np.average(rows.loc[within_90, Y], weights=weight[within_90]) if within_90.any() else 0.0
        target = (rows[Y] + fraction * within_90) / 2
        return model.fit(rows[features], target, sample_weight=weight)

    def predict(model, rows):
        return model.predict(rows[features]) if trigger else model.predict_proba(rows[features])[:, 1]

    trials = []
    for candidate in candidates:
        pr_scores = []
        brier_scores = []
        for (training, validation), timing in zip(folds, delays[1]):
            va = _quiescent_slice(validation, quiescent_only)
            fitted = train(clone(estimator).set_params(**candidate), training, timing)
            probs = predict(fitted, va)
            brier_scores.append(brier(va[Y], probs))
            pr_scores.append(float(average_precision_score(va[Y], probs)) if va[Y].any() else 0.0)
        trials.append({"parameters": candidate, "fold_pr_auc": pr_scores, "fold_brier": brier_scores})

    best = max(trials, key=lambda trial: np.mean(trial["fold_pr_auc"]))
    final = train(estimator.set_params(**best["parameters"]), fit, delays[0])
    final.save_model(str(dest / "xgboost.ubj"))

    imp = pd.DataFrame(
        {
            "feature": features,
            "importance_gain": final.feature_importances_,
        }
    ).sort_values("importance_gain", ascending=False)
    imp.to_csv(dest / "feature_importances.csv", index=False)

    return lambda origins: predict(final, origins), {
        "parameters": best["parameters"],
        "quiescent_only_training": quiescent_only,
        "training_target": "mean of 45-day label and scaled 90-day label" if trigger else "binary",
        "tuning_metric": "average_precision",
        "trials": trials,
    }


if __name__ == "__main__":
    run(
        "xgboost",
        FEATURES,
        fit_model,
        history_features=XGBOOST_HISTORY_FEATURES,
        tasks=("onset", "watch", "trigger"),
    )
