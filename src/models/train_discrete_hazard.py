import pickle
import numpy as np
import pandas as pd

if __package__:
    from .train_climatology import HISTORY_FEATURES, Y, brier, run
else:
    from train_climatology import HISTORY_FEATURES, Y, brier, run

FEATURES = [
    "log_flux_norm",
    "ivw_slope_15d",
    "flux_norm_std_30d",
    "flux_ratio_15d_to_90d",
    "days_since_flare_end",
    "interflare_phase",
    "n_obs_30d",
]
INTERVAL_DAYS = 15


def _quiescent_slice(frame: pd.DataFrame, quiescent_only: bool) -> pd.DataFrame:
    if quiescent_only and "in_flare_now" in frame.columns:
        sub = frame[frame["in_flare_now"] == 0]
        if not sub.empty and sub[Y].nunique() == 2:
            return sub
    return frame


def spline_fit(frame, features):
    from sklearn.preprocessing import SplineTransformer

    median = frame[features].median().fillna(0)
    values = frame[features].fillna(median)
    transforms = {}
    for col in features:
        # Use distinct observed quantiles; discrete predictors can have tied knots.
        knots = np.unique(values[col].quantile(np.linspace(0, 1, 7)))
        if len(knots) > 1:
            transforms[col] = SplineTransformer(
                knots=knots[:, None], degree=3, include_bias=True, extrapolation="constant"
            ).fit(values[[col]])
    return median, transforms


def design(frame, basis):
    median, transforms = basis
    values = frame[median.index].fillna(median)
    return (
        np.column_stack([transform.transform(values[[col]]) for col, transform in transforms.items()])
        if transforms
        else np.empty((len(frame), 0))
    )


def estimate(x, delay, basis, penalty, intervals=6):
    from scipy.optimize import minimize
    from scipy.special import expit

    # (0,15], (15,30], ... . After the first event its origin leaves the risk set.
    ends = INTERVAL_DAYS * np.arange(1, intervals + 1)
    risk = delay[:, None] > ends - INTERVAL_DAYS
    event = risk & (delay[:, None] <= ends)
    rough = np.eye(x.shape[1]) * 0.01
    start = 0
    for transformer in basis[1].values():
        n = transformer.n_features_out_
        diff = np.diff(np.eye(n), n=2, axis=0)
        rough[start : start + n, start : start + n] += diff.T @ diff
        start += n

    def objective(params):
        beta = params[intervals:]
        eta = (x @ beta)[:, None] + params[:intervals]
        loss = (risk * np.logaddexp(0.0, eta) - event * eta).sum()
        residual = risk * expit(eta) - event
        smooth = penalty * (rough @ beta)
        # A weak proper penalty also stabilizes intercepts in event-free intervals.
        loss += 0.5 * (beta @ smooth + 0.01 * np.sum(params[:intervals] ** 2))
        grad = np.r_[residual.sum(axis=0) + 0.01 * params[:intervals], x.T @ residual.sum(axis=1) + smooth]
        return loss / len(x), grad / len(x)

    initial = np.r_[
        np.log((event.sum(axis=0) + 0.5) / (risk.sum(axis=0) - event.sum(axis=0) + 0.5)),
        np.zeros(x.shape[1]),
    ]
    result = minimize(objective, initial, jac=True, method="L-BFGS-B", options={"maxiter": 500, "ftol": 1e-10})
    if not result.success and result.status == 1 and result.nit >= 500:
        # The penalized likelihood is convex. Its Hessian has one row per
        # coefficient, so an exact Newton trust-region step is practical here.
        def hessian(params):
            eta = (x @ params[intervals:])[:, None] + params[:intervals]
            weights = risk * expit(eta) * expit(-eta)
            cross = weights.T @ x
            intercepts = np.diag(weights.sum(axis=0) + 0.01)
            splines = x.T @ (weights.sum(axis=1)[:, None] * x) + penalty * rough
            return np.block([[intercepts, cross], [cross.T, splines]]) / len(x)

        result = minimize(
            objective, result.x, jac=True, hess=hessian, method="trust-exact", options={"gtol": 1e-5, "maxiter": 100}
        )
    if not result.success:
        raise ValueError(f"Hazard optimization failed for {len(x)} origins, penalty {penalty}: {result.message}")
    return result.x


def probability(x, params):
    intervals = len(params) - x.shape[1]
    eta = (x @ params[intervals:])[:, None] + params[:intervals]
    # log(1-h_k) = -softplus(eta_k); aggregate without rounding small hazards.
    return -np.expm1(-np.logaddexp(0, eta).sum(axis=1))


def fit_model(data, folds, fit, delays, args, dest, features):
    fit_delays, fold_delays = delays
    intervals = args.horizon // INTERVAL_DAYS
    penalties = (1.0, 10.0) if args.smoke else (0.1, 1.0, 10.0, 100.0)
    quiescent_only = getattr(args, "task", "onset") in ("trigger", "onset")

    trials = {k: [] for k in penalties}
    for (f, v), fold_delay in zip(folds, fold_delays):
        f_clean = _quiescent_slice(f, quiescent_only)
        v_clean = _quiescent_slice(v, quiescent_only)
        basis = spline_fit(f_clean, features)
        train_x, val_x = design(f_clean, basis), design(v_clean, basis)
        delay = fold_delay.loc[f_clean.index].to_numpy()
        for k in penalties:
            params = estimate(train_x, delay, basis, k, intervals)
            trials[k].append(brier(v_clean[Y], probability(val_x, params)))
    k = min(trials, key=lambda key: np.mean(trials[key]))
    fit_clean = _quiescent_slice(fit, quiescent_only)
    basis = spline_fit(fit_clean, features)
    params = estimate(design(fit_clean, basis), fit_delays.loc[fit_clean.index].to_numpy(), basis, k, intervals)
    with (dest / "hazard.pkl").open("wb") as file:
        pickle.dump(
            {
                "basis": basis,
                "params": params,
                "features": features,
                "interval_days": INTERVAL_DAYS,
                "intervals": intervals,
            },
            file,
        )
    return lambda frame: probability(design(frame, basis), params), {
        "penalty": k,
        "quiescent_only_training": quiescent_only,
        "fold_brier": trials,
        "interval_days": INTERVAL_DAYS,
        "intervals": intervals,
        "calibrated_interval_survival": "(1 - raw_interval_hazard) ** cumulative_hazard_scale",
    }


if __name__ == "__main__":
    run(
        "discrete_hazard",
        FEATURES,
        fit_model,
        history_features=HISTORY_FEATURES,
        tasks=("onset", "trigger"),
        requires_timing=True,
    )
