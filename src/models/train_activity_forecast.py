"""Forecast activity in the horizon, then the requested event conditional on activity."""
import numpy as np
import pandas as pd

if __package__:
    from .forecast_targets import MIN_FLARE_OBSERVATIONS, event_bin_ranges
    from .train_climatology import S, T, Y, run, shift_labels
    from .xgboost_forecast import FEATURES, XGBOOST_HISTORY_FEATURES, xgboost_spec
else:
    from forecast_targets import MIN_FLARE_OBSERVATIONS, event_bin_ranges
    from train_climatology import S, T, Y, run, shift_labels
    from xgboost_forecast import FEATURES, XGBOOST_HISTORY_FEATURES, xgboost_spec


def activity_labels(fit, args):
    """Auxiliary training outcomes. A positive task label always passes the first stage."""
    obs = pd.read_csv(args.observations_csv, usecols=[S, T, "flux"])
    obs = obs[obs[T] <= fit[T].max() + args.horizon].sort_values([S, T])
    observations = dict(tuple(obs.groupby(S)))
    events = {}
    if args.task == "trigger":
        catalogue = pd.read_csv(args.events_csv, usecols=[S, "start_MJD", "end_MJD"])
        events = dict(tuple(catalogue.groupby(S)))
    activity = pd.Series(False, index=fit.index)
    for source, rows in fit.groupby(S):
        curve = observations[source]
        time = curve[T].to_numpy()
        if args.task == "watch":
            bright = curve.flux.to_numpy() > curve.flux.quantile(.7)
            minimum = 6
        else:
            if source not in events:
                continue
            ev = events[source]
            _, first, stop = event_bin_ranges(time, ev.start_MJD.to_numpy(), ev.end_MJD.to_numpy())
            bright = np.zeros(len(time), dtype=bool)
            for lo, hi in zip(first, stop):
                if hi - lo >= MIN_FLARE_OBSERVATIONS:
                    bright[lo:hi] = True
            minimum = MIN_FLARE_OBSERVATIONS
        count = np.r_[0, bright.cumsum()]
        origin = rows[T].to_numpy()
        left = np.searchsorted(time, origin, side="right")
        right = np.searchsorted(time, origin + args.horizon, side="right")
        activity.loc[rows.index] = count[right] - count[left] >= minimum
    return activity


def fit_model(data, folds, fit, delays, args, dest, features):
    activity = activity_labels(fit, args)
    if args.placebo:
        _, activity = shift_labels(fit, activity, args.seed + 2 * len(folds))
    gate = activity | fit[Y].astype(bool)
    trigger = args.task == "trigger"
    weight = pd.Series(1.0, index=fit.index)
    if trigger and "in_flare_now" in fit:
        weight.loc[fit.in_flare_now.eq(1)] = .25

    def train(rows, labels, name):
        if labels.nunique() < 2:
            constant = float(labels.mean()) if len(labels) else 0.0
            return lambda origins: np.full(len(origins), constant), constant
        model, _ = xgboost_spec(args.seed, jobs=2, trees=12 if args.smoke else 220, soft_target=True)
        model.set_params(max_depth=2 if trigger else 3, learning_rate=.05, min_child_weight=60 if trigger else 40)
        model.fit(rows[features], labels.astype(float), sample_weight=weight.loc[rows.index])
        model.save_model(dest / f"{name}.ubj")
        return lambda origins: model.predict(origins[features]), None

    first, first_constant = train(fit, gate, "activity")
    second, second_constant = train(fit[gate], fit.loc[gate, Y], "conditional")
    return lambda origins: first(origins) * second(origins), {
        "activity_rows": int(gate.sum()), "activity_constant": first_constant,
        "conditional_constant": second_constant, "renewal_days": args.horizon if trigger else None,
    }


if __name__ == "__main__":
    run("activity_forecast", FEATURES, fit_model, history_features=XGBOOST_HISTORY_FEATURES,
        tasks=("watch", "trigger"), refit_on_dev=True, renew_alerts=True)
