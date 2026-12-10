import argparse
import os
import time as pytime
import warnings
from contextlib import nullcontext
from functools import cached_property, partial
from itertools import islice
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

BAYESIAN_BLOCKS_P0 = 0.05
PELT_FACTORS = {"linear": 2, "rbf": 1, "normal": 3}
METHODS = ["bayesian-blocks", *(f"pelt-{cost}" for cost in PELT_FACTORS), "window", "hmm"]
COLUMNS = ["source", "method", "start_MJD", "end_MJD", "n_obs", "mean_flux",
           "flux_std", "fitted_flux", "slope_per_day", "state"]


def read_observations(path):
    """Read cleaned light-curve rows eligible for segmentation."""
    required = ["source", "time_MJD", "flux", "flux_error"]
    df = pd.read_csv(path, usecols=lambda c: c in required or c == "ts")
    if missing := set(required).difference(df.columns):
        raise ValueError(f"{path} lacks observation columns {', '.join(sorted(missing))}")
    df = df.replace([np.inf, -np.inf], np.nan).dropna(subset=required)
    return df[(df["flux"] > 0) & (df["flux_error"] > 0)]


def read_segment_table(path, method, train_end_mjd=None):
    frame = pd.read_csv(path, dtype={"train_end_MJD": str})
    if missing := set(COLUMNS).difference(frame.columns):
        raise ValueError(f"{path} lacks segment columns {', '.join(sorted(missing))}")
    if train_end_mjd is None:
        if "train_end_MJD" in frame:
            raise ValueError(f"{path} must contain full light-curve fits")
    elif "train_end_MJD" not in frame or not frame["train_end_MJD"].map(float).eq(train_end_mjd).all():
        raise ValueError(f"{path} must be fitted with --train-end-mjd {train_end_mjd:g}")

    required_numbers = ["start_MJD", "end_MJD", "n_obs", "fitted_flux"]
    if method == "pelt-linear":
        required_numbers.append("slope_per_day")
    if method == "hmm":
        required_numbers.append("state")
    numbers = frame[required_numbers].apply(pd.to_numeric, errors="coerce")
    if (frame["source"].isna().any() or not frame["method"].eq(method).all()
            or not np.isfinite(numbers.to_numpy(dtype=float)).all()
            or (numbers["end_MJD"] < numbers["start_MJD"]).any()
            or (numbers["n_obs"] <= 0).any() or (numbers["n_obs"] % 1 != 0).any()):
        raise ValueError(f"{path} contains invalid {method} segments")
    return frame


def segment(method, time, flux, error, args):
    n = len(time)
    if method == "bayesian-blocks":
        from astropy.stats import PointMeasures

        class CachedPointMeasures(PointMeasures):
            # Astropy inspects the same fitness signature several times per candidate endpoint.
            @cached_property
            def _fitness_args(self):
                return super()._fitness_args

        edges = CachedPointMeasures(p0=args.p0).fit(time, flux.copy(), error)
        cuts = [0, *np.searchsorted(time, edges[1:-1]), n]
        return [
            (edges[k], edges[k + 1], i, j, np.average(flux[i:j], weights=error[i:j]**-2),
             None, None)
            for k, (i, j) in enumerate(zip(cuts, cuts[1:]))
        ]

    center, scale = flux.mean(), flux.std()
    signal = (flux - center) / (scale or 1)
    penalty = args.penalty_scale * np.log(n)
    days = time - time[0]
    states = state_means = None

    if method.startswith("pelt-"):
        if n < args.min_size:
            return []
        import ruptures as rpt

        cost = method.removeprefix("pelt-")
        pen = PELT_FACTORS[cost] * penalty
        data = np.column_stack((signal, np.ones(n), days)) if cost == "linear" else signal
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message=r"New behaviour in v1\.1\.5:.*",
                                    category=UserWarning, module=r"ruptures\.costs\.costnormal")
            # CostRbf has unit diagonal; KernelCPD clips self-similarity to exp(-0.01).
            # Over K segments their costs differ by (n - K) * diagonal_delta.
            diagonal_delta = -np.expm1(-0.01)
            if cost == "rbf" and n >= 2 * args.min_size and pen > diagonal_delta:
                detector = rpt.KernelCPD(kernel="rbf", min_size=args.min_size, jump=1)
                pen -= diagonal_delta
            else:
                detector = rpt.Pelt(model=cost, min_size=args.min_size, jump=1)
        ends = detector.fit(data).predict(pen=pen)
    elif method == "window":
        if n <= args.window_width:
            return []
        import ruptures as rpt

        ends = rpt.Window(width=args.window_width, model="l2", jump=1).fit(signal).predict(
            pen=penalty
        )
    else:
        if n < 3 * args.hmm_states or np.unique(flux).size < args.hmm_states:
            return []
        from hmmlearn.hmm import GaussianHMM

        values = signal[:, None]
        hmm = GaussianHMM(n_components=args.hmm_states, transmat_prior=1.01,
                          n_iter=200, random_state=0).fit(values)
        order = np.argsort(hmm.means_[:, 0])
        states = np.argsort(order)[hmm.predict(values)] + 1
        state_means = center + scale * hmm.means_[order, 0]
        ends = [*(np.flatnonzero(np.diff(states)) + 1), n]

    edges = np.r_[time[0], (time[:-1] + time[1:]) / 2, time[-1]]
    segments = []
    for i, j in zip([0, *ends[:-1]], ends):
        slope = state = None
        level = flux[i:j].mean()
        if method == "pelt-linear":
            slope = np.linalg.lstsq(
                np.column_stack((np.ones(j - i), days[i:j])), signal[i:j], rcond=None
            )[0][1] * scale
        elif states is not None:
            state = states[i]
            level = state_means[state - 1]
        segments.append((edges[i], edges[j], i, j, level, slope, state))
    return segments


def plot_source(source, time, flux, error, fits, path, dpi):
    from matplotlib.figure import Figure

    fig = Figure(figsize=(10, max(4, 2 * len(fits))), layout="constrained")
    axes = fig.subplots(len(fits), sharex=True, sharey=True, squeeze=False)[:, 0]
    fig.suptitle(source)
    fig.supylabel("Photon flux (ph/cm²/s)")
    axes[-1].set_xlabel("Time (MJD)")
    for ax, (method, segments) in zip(axes, fits.items()):
        ax.set_title(method, loc="left")
        ax.errorbar(time, flux, yerr=error, fmt=".", ms=3, lw=0.7, alpha=0.5)
        if not segments:
            ax.text(0.02, 0.9, "Insufficient data for this method", transform=ax.transAxes)
            continue
        if method == "bayesian-blocks":
            ax.stairs([row[4] for row in segments],
                      [segments[0][0], *(row[1] for row in segments)],
                      baseline=None, color="tab:red")
            continue
        for start, end, i, j, level, slope, _ in segments:
            if slope is None:
                ax.hlines(level, start, end, color="tab:red")
            else:
                bounds = time[[i, j - 1]]
                ax.plot(bounds, level + slope * (bounds - time[i:j].mean()), color="tab:red")
            if i:
                ax.axvline(start, color="tab:red", alpha=0.4, lw=0.7)
    fig.savefig(path, dpi=dpi)


def fit_source(item, methods, args):
    source, obs = item
    start = pytime.perf_counter()
    time, flux, error = obs.sort_values("time_MJD")[["time_MJD", "flux", "flux_error"]].to_numpy(dtype=float).T
    fits = {method: segment(method, time, flux, error, args) for method in methods}
    return source, time, flux, error, fits, pytime.perf_counter() - start


def source_fits(observations, methods, args, jobs):
    groups = (item for item in observations.groupby("source", sort=False) if len(item[1]) >= 2)
    fit = partial(fit_source, methods=methods, args=args)
    with Pool(jobs) if jobs > 1 else nullcontext() as pool:
        ordered_map = pool.imap if pool else map
        remaining = args.limit
        while remaining is None or remaining > 0:
            # A short source can yield no segments. Only those with fits count toward --limit.
            batch = groups if remaining is None else islice(groups, remaining)
            successful = 0
            attempted = 0
            for result in ordered_map(fit, batch):
                attempted += 1
                if any(result[4].values()):
                    successful += 1
                    yield result
            if remaining is None or attempted < remaining:
                break
            remaining -= successful


def main():
    ap = argparse.ArgumentParser(description="Segment cleaned Fermi-LAT light curves by source.")
    ap.add_argument("input_csv", help="combined cleaned light curves")
    ap.add_argument("--mode", default="bayesian-blocks",
                    help="comma-separated methods (default: bayesian-blocks)")
    ap.add_argument("--out", type=Path,
                    help="output directory (default: cleaned/segmentation, or its training subdirectory)")
    ap.add_argument("--train-end-mjd", type=float, help="fit only observations before this MJD")
    ap.add_argument("--plots", type=int, default=0, help="maximum source PNGs (default: 0)")
    ap.add_argument("--dpi", type=int, default=300, help="PNG resolution (default: 300)")
    ap.add_argument("--jobs", type=int, default=min(4, os.cpu_count() or 1),
                    help="parallel source fits (default: up to 4 CPUs; use 1 for serial)")
    ap.add_argument("--limit", type=int, help="fit at most this many sources")
    ap.add_argument("--p0", type=float, default=BAYESIAN_BLOCKS_P0)
    ap.add_argument("--min-size", type=int, default=10, help="minimum PELT segment detections")
    ap.add_argument("--penalty-scale", type=float, default=1, help="multiply PELT and window penalties")
    ap.add_argument("--window-width", type=int, default=40, help="total detections in each window")
    ap.add_argument("--hmm-states", type=int, default=2, help="number of Gaussian HMM states")
    args = ap.parse_args()
    if args.jobs < 1:
        ap.error("--jobs must be positive")
    if not 0 < args.p0 < 1:
        ap.error("--p0 must be between 0 and 1")
    if args.min_size < 3 or args.window_width < 4 or args.window_width % 2 or args.hmm_states < 2:
        ap.error("use --min-size >= 3, an even --window-width >= 4, and --hmm-states >= 2")
    if not np.isfinite(args.penalty_scale) or args.penalty_scale <= 0:
        ap.error("--penalty-scale must be positive and finite")
    if args.plots < 0 or (args.limit is not None and args.limit < 0):
        ap.error("--plots and --limit must be nonnegative")
    if args.dpi < 1:
        ap.error("--dpi must be positive")
    if args.train_end_mjd is not None and not np.isfinite(args.train_end_mjd):
        ap.error("--train-end-mjd must be finite")

    mode_groups = {"all": METHODS, "pelt": [f"pelt-{cost}" for cost in PELT_FACTORS]}
    methods = {}
    for mode in args.mode.split(","):
        mode = mode.strip()
        if mode not in METHODS and mode not in mode_groups:
            ap.error(f"unknown mode {mode!r}. Choose from {', '.join([*METHODS, *mode_groups])}")
        methods.update(dict.fromkeys(mode_groups.get(mode, [mode])))

    observations = read_observations(args.input_csv)
    if args.out is None:
        args.out = Path("cleaned/segmentation")
        if args.train_end_mjd is not None:
            args.out /= "training"
    if args.train_end_mjd is not None:
        observations = observations[observations["time_MJD"] < args.train_end_mjd]

    args.out.mkdir(parents=True, exist_ok=True)
    rows = {method: [] for method in methods}
    plot_tag = "_".join(methods)
    fitted = 0
    total_sources = observations["source"].nunique()
    if args.limit is not None:
        total_sources = min(total_sources, args.limit)
    t_start = pytime.perf_counter()

    jobs = min(args.jobs, total_sources)
    for source, time, flux, error, fits, dt in source_fits(observations, methods, args, jobs):
        for method, segments in fits.items():
            for start, end, i, j, level, slope, state in segments:
                mean = level if method == "bayesian-blocks" else flux[i:j].mean()
                rows[method].append((source, method, start, end, j - i, mean, flux[i:j].std(),
                                     level, slope, state))
        if fitted < args.plots:
            path = args.out / f"{source}_{plot_tag}.png"
            plot_source(source, time, flux, error, fits, path, args.dpi)
        fitted += 1
        avg_dt = (pytime.perf_counter() - t_start) / fitted
        eta_min = avg_dt * (total_sources - fitted) / 60.0
        print(f"[{fitted}/{total_sources}] {source} ({dt:.1f}s | ETA: {eta_min:.1f} min)", flush=True)

    for method, method_rows in rows.items():
        result = pd.DataFrame(method_rows, columns=COLUMNS)
        result["state"] = result["state"].astype("Int64")
        if args.train_end_mjd is not None:
            result["train_end_MJD"] = args.train_end_mjd
        result.to_csv(args.out / f"segments_{method}.csv", index=False)
    print(f"Fitted {fitted} sources. Wrote {len(rows)} CSVs and "
          f"{min(fitted, args.plots)} PNGs to {args.out}.", flush=True)


if __name__ == "__main__":
    main()