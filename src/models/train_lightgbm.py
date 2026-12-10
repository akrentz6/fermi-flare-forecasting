"""Pooled LightGBM on the whitelisted causal engineered predictors.

python -B src/models/train_lightgbm.py --output-dir /tmp/lat-run
python -B src/models/train_lightgbm.py --task watch --output-dir /tmp/lat-run
python -B src/models/train_lightgbm.py --task trigger --output-dir /tmp/lat-run
python -B src/models/train_lightgbm.py --smoke --output-dir /tmp/lat-smoke
"""
if __package__:
    from .train_climatology import FEATURES, HISTORY_FEATURES, LEGACY_FEATURES, Y, brier, np, run
else:
    from train_climatology import FEATURES, HISTORY_FEATURES, LEGACY_FEATURES, Y, brier, np, run


def fit_model(data, folds, fit, delays, args, dest, features):
    try:
        import lightgbm as lgb
    except (ImportError, OSError) as exc:
        raise ValueError(f"Install lightgbm and its OpenMP runtime (macOS: brew install libomp): {exc}") from exc

    def train(training, leaves, rounds, validation=None):
        params = dict(objective="binary", metric="None", num_leaves=leaves,
                      learning_rate=.05, min_data_in_leaf=30, lambda_l2=1.,
                      seed=args.seed, verbosity=-1, num_threads=2,
                      deterministic=True, force_col_wise=True)
        kwargs = {}
        if validation is not None:

            def validation_brier(probabilities, dataset):
                return "brier", brier(dataset.get_label(), probabilities), False

            kwargs.update(valid_sets=[validation], feval=validation_brier,
                          callbacks=[lgb.early_stopping(3 if args.smoke else 20, verbose=False)])
        return lgb.train(params, training, num_boost_round=rounds, **kwargs)

    trials = [dict(leaves=leaves, fold_brier=[], rounds=[]) for leaves in (7, 15)]
    for f, v in folds:
        training = lgb.Dataset(f[features], label=f[Y])
        val_x = v[features]
        validation = lgb.Dataset(val_x, label=v[Y], reference=training)
        for trial in trials:
            m = train(training, trial["leaves"], 12 if args.smoke else 400, validation)
            trial["fold_brier"].append(brier(v[Y], m.predict(val_x, num_threads=2)))
            trial["rounds"].append(m.best_iteration or m.current_iteration())
    best = min(trials, key=lambda row: np.mean(row["fold_brier"]))
    rounds = max(1, round(np.mean(best["rounds"])))
    final = train(lgb.Dataset(fit[features], label=fit[Y]), best["leaves"], rounds)
    final.save_model(str(dest/"lightgbm.txt"))
    return (lambda origins: final.predict(origins[features], num_threads=2),
            {"leaves": best["leaves"], "rounds": rounds, "trials": trials, "missing": "native LightGBM"})


if __name__ == "__main__":
    run("lightgbm", FEATURES, fit_model, __doc__, legacy_features=LEGACY_FEATURES,
        history_features=HISTORY_FEATURES, tasks=("onset", "watch", "trigger"))

