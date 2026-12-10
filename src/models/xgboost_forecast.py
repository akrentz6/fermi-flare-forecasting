import numpy as np
from sklearn.base import clone
from sklearn.model_selection import ParameterGrid

if __package__:
    from .train_climatology import HISTORY_FEATURES, Y, brier, run
else:
    from train_climatology import HISTORY_FEATURES, Y, brier, run

XGBOOST_HISTORY_FEATURES = (*HISTORY_FEATURES, "flare_duty_cycle_180d", "flare_duty_cycle_365d")
FEATURES = [
    "gap_days",
    "flux_error_norm",
    "log_flux_norm",
    "flux_norm_mean_15d",
    "flux_norm_max_15d",
    "flux_norm_std_15d",
    "n_obs_15d",
    "flux_trend_15d",
    "flux_norm_mean_30d",
    "flux_norm_max_30d",
    "flux_norm_std_30d",
    "n_obs_30d",
    "flux_trend_30d",
    "max_gap_30d",
    "inv_var_mean_30d",
    "flux_norm_mean_90d",
    "flux_norm_max_90d",
    "flux_norm_std_90d",
    "n_obs_90d",
    "flux_trend_90d",
    "time_since_window_max_90d",
    "flux_norm_mean_365d",
    "flux_norm_max_365d",
    "flux_norm_std_365d",
    "n_obs_365d",
    "flux_trend_365d",
    "flux_ratio_to_median_180d",
    "flux_ratio_to_median_365d",
    "flux_ratio_to_q70_365d",
    "mean15d_ratio_to_q70_365d",
    "flux_ratio_15d_to_90d",
    "flux_ratio_15d_to_30d",
    "flux_ratio_30d_to_365d",
    "flux_ratio_90d_to_365d",
    "peak_ratio_15d_to_90d",
    "flux_acceleration_15d_vs_90d",
    "log_flux_diff_15d",
    "cadence_ratio_15d_to_90d",
    "expanding_q70_ratio",
    "expanding_zscore",
    "z_flux_90d",
    "z_flux_365d",
    "elevated_and_rising",
    "elevated_and_accelerating",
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


def xgboost_spec(seed=42, jobs=1, trees=220):
    try:
        from xgboost import XGBClassifier
    except (ImportError, OSError) as exc:
        raise ValueError(f"Install xgboost and its runtime to use XGBoost: {exc}") from exc
    estimator = XGBClassifier(
        objective="binary:logistic",
        eval_metric="aucpr",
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


def fit_model(data, folds, fit, delays, args, dest, features):
    estimator, grid = xgboost_spec(args.seed, jobs=2, trees=12 if args.smoke else 220)
    candidates = list(ParameterGrid(grid))
    if args.smoke:
        candidates = candidates[:1]
    trials = []
    for candidate in candidates:
        errors = []
        for training, validation in folds:
            fitted = clone(estimator).set_params(**candidate).fit(training[features], training[Y])
            errors.append(brier(validation[Y], fitted.predict_proba(validation[features])[:, 1]))
        trials.append({"parameters": candidate, "fold_brier": errors})
    best = min(trials, key=lambda trial: np.mean(trial["fold_brier"]))
    final = estimator.set_params(**best["parameters"]).fit(fit[features], fit[Y])
    final.save_model(str(dest / "xgboost.ubj"))
    return lambda origins: final.predict_proba(origins[features])[:, 1], {
        "parameters": best["parameters"], "trials": trials,
    }


if __name__ == "__main__":
    run("xgboost", FEATURES, fit_model, history_features=XGBOOST_HISTORY_FEATURES,
        tasks=("onset", "watch", "trigger"))