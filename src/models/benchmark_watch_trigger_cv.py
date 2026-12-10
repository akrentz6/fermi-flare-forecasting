"""Refit the cohort benchmark's XGBoost candidate on matched source folds."""
import numpy as np
from sklearn.base import clone
from sklearn.model_selection import ParameterGrid

if __package__:
    from .compare_models_and_regimes import FEATURE_COLS, build_model_specs
    from .train_climatology import HISTORY_FEATURES, Y, brier, run
else:
    from compare_models_and_regimes import FEATURE_COLS, build_model_specs
    from train_climatology import HISTORY_FEATURES, Y, brier, run


def fit_model(data, folds, fit, delays, args, dest, features):
    estimator, grid, _ = build_model_specs()["xgboost"]
    estimator.set_params(random_state=args.seed, n_jobs=2)
    candidates = list(ParameterGrid(grid))
    if args.smoke:
        candidates = candidates[:1]
        estimator.set_params(n_estimators=12)
    trials = []
    for candidate in candidates:
        errors = []
        for training, validation in folds:
            model = clone(estimator).set_params(**candidate).fit(training[features], training[Y])
            errors.append(brier(validation[Y], model.predict_proba(validation[features])[:, 1]))
        trials.append({"parameters": candidate, "fold_brier": errors})
    best = min(trials, key=lambda trial: np.mean(trial["fold_brier"]))
    final = estimator.set_params(**best["parameters"]).fit(fit[features], fit[Y])
    final.save_model(str(dest / "xgboost.ubj"))
    return lambda origins: final.predict_proba(origins[features])[:, 1], {
        "parameters": best["parameters"], "trials": trials,
    }


if __name__ == "__main__":
    base_features = [name for name in FEATURE_COLS if name not in HISTORY_FEATURES]
    run("xgboost", base_features, fit_model, __doc__, history_features=HISTORY_FEATURES,
        tasks=("watch", "trigger"))
