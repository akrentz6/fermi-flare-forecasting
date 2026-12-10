"""Build causal 365d variability features, time-decayed precision-weighted EMAs, and WATCH/TRIGGER targets."""
import argparse
import os
from contextlib import nullcontext
from functools import partial
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

if __package__:
    from .flare_history import history_features
    from .models.forecast_targets import (
        MIN_FLARE_OBSERVATIONS, ONSET_TARGET, TRIGGER_DAYS, TRIGGER_TARGET, WATCH_DAYS,
        WATCH_TARGET, event_bin_ranges,
    )
else:
    from flare_history import history_features
    from models.forecast_targets import (
        MIN_FLARE_OBSERVATIONS, ONSET_TARGET, TRIGGER_DAYS, TRIGGER_TARGET, WATCH_DAYS,
        WATCH_TARGET, event_bin_ranges,
    )


def compute_causal_time_ewm(
    t: np.ndarray,
    flux_norm: np.ndarray,
    flux_err_norm: np.ndarray,
    half_life_days: float,
    max_lookback_days: float = 365.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute strictly causal continuous-time exponential + inverse-variance weighted stats.

    Weights each past observation t_j <= t_i by:
        w_ij = exp(-ln(2) * (t_i - t_j) / half_life_days) / (sigma_j^2 + sigma_floor^2)
    Returns (weighted_mean, weighted_std, effective_sample_size).
    """
    n = len(t)
    w_mean = np.empty(n, dtype=float)
    w_std = np.zeros(n, dtype=float)
    n_eff = np.ones(n, dtype=float)

    lam = np.log(2.0) / max(half_life_days, 1e-3)
    # The error floor at each origin comes from its trailing observations.
    valid_err = np.where(np.isfinite(flux_err_norm) & (flux_err_norm > 0), flux_err_norm, np.nan)

    left_idx = np.searchsorted(t, t - max_lookback_days, side="left")
    for i in range(n):
        lo = left_idx[i]
        dt = t[i] - t[lo:i + 1]
        errors = valid_err[lo:i + 1]
        observed = errors[np.isfinite(errors)]
        typical_error = np.median(observed) if observed.size else 0.1
        sigma_floor = max(typical_error * 0.5, 0.05)
        variance = np.where(np.isfinite(errors), errors, typical_error)**2 + sigma_floor**2
        w = np.exp(-lam * dt) / variance
        w_sum = float(np.sum(w))
        if w_sum <= 0.0:
            w_mean[i] = flux_norm[i]
            continue
        vals = flux_norm[lo:i + 1]
        mu = float(np.sum(w * vals) / w_sum)
        w_mean[i] = mu
        w2_sum = float(np.sum(w * w))
        n_eff[i] = (w_sum * w_sum) / max(w2_sum, 1e-12)
        if i > lo:
            var = float(np.sum(w * (vals - mu) ** 2) / w_sum)
            w_std[i] = np.sqrt(max(var, 0.0))

    return w_mean, w_std, n_eff


def build_source_features(obs: pd.DataFrame, events: pd.DataFrame, train_end_mjd: float) -> pd.DataFrame:
    obs = obs.sort_values("time_MJD").reset_index(drop=True).copy()
    t = obs["time_MJD"].to_numpy(dtype=float)
    n = len(obs)

    # 1. Point-in-time & cadence features (strictly causal: uses <= t only)
    fn_arr = obs["flux_norm"].to_numpy(dtype=float)
    fe_arr = obs["flux_error_norm"].to_numpy(dtype=float)
    gap_arr = obs["gap_days"].to_numpy(dtype=float) if "gap_days" in obs.columns else np.r_[np.nan, np.diff(t)]

    log_fn = np.log10(np.clip(fn_arr, 1e-6, None))
    obs["log_flux_norm"] = log_fn
    obs["snr"] = obs["flux"] / obs["flux_error"].replace(0, np.nan)

    # 2. Continuous-time recency-decayed & inverse-variance weighted averages (7d, 21d, 60d half-lives)
    for hl in (7, 21, 60):
        ew_mu, ew_sd, ew_neff = compute_causal_time_ewm(t, fn_arr, fe_arr, half_life_days=float(hl), max_lookback_days=365.0)
        obs[f"ewm_flux_{hl}d"] = ew_mu
        obs[f"ewm_std_{hl}d"] = ew_sd
        obs[f"ewm_neff_{hl}d"] = ew_neff
        obs[f"ewm_z_{hl}d"] = (fn_arr - ew_mu) / (ew_sd + 0.05)

    # Recency-weighted MACD-style onset crossovers & acceleration
    obs["ewm_ratio_7d_to_21d"] = obs["ewm_flux_7d"] / np.maximum(obs["ewm_flux_21d"], 1e-4)
    obs["ewm_ratio_7d_to_60d"] = obs["ewm_flux_7d"] / np.maximum(obs["ewm_flux_60d"], 1e-4)
    obs["ewm_ratio_21d_to_60d"] = obs["ewm_flux_21d"] / np.maximum(obs["ewm_flux_60d"], 1e-4)
    obs["ewm_macd_7d_60d"] = obs["ewm_flux_7d"] - obs["ewm_flux_60d"]
    obs["ewm_macd_21d_60d"] = obs["ewm_flux_21d"] - obs["ewm_flux_60d"]
    obs["ewm_signal_accel"] = obs["ewm_macd_7d_60d"] - obs["ewm_macd_21d_60d"]

    # 3. Causal trailing rolling features up to 365 days (15d, 30d, 90d, 180d, 365d)
    inv_var = np.where(np.isfinite(fe_arr) & (fe_arr > 0), 1.0 / (fe_arr ** 2), 0.0)

    for win in (15, 30, 90, 180, 365):
        left_idx = np.searchsorted(t, t - win, side="left")
        n_obs_win = np.arange(1, n + 1) - left_idx
        mean_fn, max_fn, std_fn = np.empty((3, n), dtype=float)
        med_fn = np.empty(n, dtype=float) if win in (180, 365) else None
        q70_fn = np.empty(n, dtype=float) if win == 365 else None
        time_since_max = np.zeros(n, dtype=float) if win == 90 else None
        max_gap_win = np.full(n, np.nan, dtype=float) if win == 30 else None
        ivw_mean_win = np.full(n, np.nan, dtype=float) if win == 30 else None

        for width in np.unique(n_obs_win):
            rows = np.flatnonzero(n_obs_win == width)
            windows = np.lib.stride_tricks.sliding_window_view(fn_arr, width)
            t_windows = np.lib.stride_tricks.sliding_window_view(t, width) if win == 90 else None
            g_windows = np.lib.stride_tricks.sliding_window_view(gap_arr, width) if win == 30 else None
            w_windows = np.lib.stride_tricks.sliding_window_view(inv_var, width) if win == 30 else None

            batch_size = max(1, 262144 // width)
            for start in range(0, len(rows), batch_size):
                batch = rows[start:start + batch_size]
                starts = left_idx[batch]
                values = windows[starts]
                mean_fn[batch] = np.nanmean(values, axis=1)
                max_fn[batch] = np.nanmax(values, axis=1)
                std_fn[batch] = np.nanstd(values, axis=1) if width > 1 else 0.0

                if win in (180, 365):
                    med_fn[batch] = np.nanmedian(values, axis=1)
                if win == 365:
                    q70_fn[batch] = np.nanquantile(values, 0.70, axis=1)

                if win == 90:
                    argmax_pos = np.nanargmax(values, axis=1)
                    t_max = t_windows[starts][np.arange(len(batch)), argmax_pos]
                    time_since_max[batch] = t[batch] - t_max

                if win == 30:
                    if width > 1:
                        inner_gaps = g_windows[starts][:, 1:]
                        max_gap_win[batch] = np.nanmax(inner_gaps, axis=1)
                    w_vals = w_windows[starts]
                    w_sum = np.sum(w_vals, axis=1)
                    wf_sum = np.sum(w_vals * values, axis=1)
                    ivw_mean_win[batch] = np.where(w_sum > 0, wf_sum / np.where(w_sum > 0, w_sum, 1.0), mean_fn[batch])

        elapsed = t - t[left_idx]
        slope_fn = np.divide(fn_arr - fn_arr[left_idx], elapsed, out=np.zeros_like(t), where=elapsed > 0)

        if win != 180:
            obs[f"flux_norm_mean_{win}d"] = mean_fn
            obs[f"flux_norm_max_{win}d"] = max_fn
            obs[f"flux_norm_std_{win}d"] = std_fn
            obs[f"n_obs_{win}d"] = n_obs_win
            obs[f"flux_trend_{win}d"] = slope_fn

        if win == 180:
            obs["flux_ratio_to_median_180d"] = fn_arr / np.maximum(med_fn, 1e-4)
        if win == 365:
            obs["flux_ratio_to_median_365d"] = fn_arr / np.maximum(med_fn, 1e-4)
            obs["flux_ratio_to_q70_365d"] = fn_arr / np.maximum(q70_fn, 1e-4)
            obs["mean15d_ratio_to_q70_365d"] = obs["flux_norm_mean_15d"] / np.maximum(q70_fn, 1e-4)
            obs["ewm7d_ratio_to_q70_365d"] = obs["ewm_flux_7d"] / np.maximum(q70_fn, 1e-4)
        if win == 90:
            obs["time_since_window_max_90d"] = time_since_max
        if win == 30:
            obs["max_gap_30d"] = max_gap_win
            obs["inv_var_mean_30d"] = ivw_mean_win

    # 4. Rise vs. decay momentum & multi-scale ratios
    obs["flux_ratio_15d_to_90d"] = obs["flux_norm_mean_15d"] / obs["flux_norm_mean_90d"].replace(0, np.nan)
    obs["flux_ratio_15d_to_30d"] = obs["flux_norm_mean_15d"] / obs["flux_norm_mean_30d"].replace(0, np.nan)
    obs["flux_ratio_30d_to_365d"] = obs["flux_norm_mean_30d"] / obs["flux_norm_mean_365d"].replace(0, np.nan)
    obs["flux_ratio_90d_to_365d"] = obs["flux_norm_mean_90d"] / obs["flux_norm_mean_365d"].replace(0, np.nan)
    obs["peak_ratio_15d_to_90d"] = obs["flux_norm_max_15d"] / (obs["flux_norm_max_90d"] + 1e-6)
    obs["flux_acceleration_15d_vs_90d"] = obs["flux_trend_15d"] - obs["flux_trend_90d"]
    obs["log_flux_diff_15d"] = obs["log_flux_norm"] - np.log10(np.clip(obs["flux_norm_mean_15d"], 1e-6, None))
    obs["cadence_ratio_15d_to_90d"] = (obs["n_obs_15d"] / 15.0) / (obs["n_obs_90d"] / 90.0).replace(0, np.nan)

    # 5. Causal source-relative calibration (strictly expanding up to index i)
    fn_series = pd.Series(fn_arr)
    log_series = pd.Series(log_fn)
    exp_q70 = fn_series.expanding(min_periods=10).quantile(0.70).to_numpy()
    exp_mean = log_series.expanding(min_periods=10).mean().to_numpy()
    exp_std = log_series.expanding(min_periods=10).std().to_numpy()

    obs["expanding_q70_ratio"] = np.where(np.isfinite(exp_q70) & (exp_q70 > 0), fn_arr / exp_q70, fn_arr)
    obs["expanding_zscore"] = np.where(np.isfinite(exp_std) & (exp_std > 1e-6), (log_fn - exp_mean) / exp_std, 0.0)
    obs["z_flux_90d"] = (fn_arr - obs["flux_norm_mean_90d"].to_numpy()) / (obs["flux_norm_std_90d"].to_numpy() + 1e-3)
    obs["z_flux_365d"] = (fn_arr - obs["flux_norm_mean_365d"].to_numpy()) / (obs["flux_norm_std_365d"].to_numpy() + 1e-3)

    obs["elevated_and_rising"] = obs["log_flux_norm"] * np.clip(obs["flux_trend_15d"], -1.0, 1.0)
    obs["elevated_and_accelerating"] = obs["log_flux_norm"] * (obs["flux_ratio_15d_to_90d"] - 1.0)
    obs["ewm_elevated_and_rising"] = np.log10(np.clip(obs["ewm_flux_7d"], 1e-6, None)) * np.clip(obs["ewm_macd_7d_60d"], -2.0, 2.0)

    # 6. Retrospective outcomes from the catalogue.
    in_flare_now = np.zeros(n, dtype=np.int8)
    valid_onset_mjds = np.empty(0)
    onset_90d = np.zeros(n, dtype=np.int8)

    if not events.empty:
        ev_start = events["start_MJD"].to_numpy(dtype=float)
        ev_end = events["end_MJD"].to_numpy(dtype=float)
        starts = np.sort(ev_start)
        onset_90d[:] = (np.searchsorted(starts, t + WATCH_DAYS, side="right")
                        > np.searchsorted(starts, t, side="right"))
        starts, first, stop = event_bin_ranges(t, ev_start, ev_end)
        for lo, hi in zip(first, stop):
            in_flare_now[lo:hi] = 1
        valid_onset_mjds = np.sort(starts[stop - first >= MIN_FLARE_OBSERVATIONS])

    cum_flare = np.concatenate(([0], np.cumsum(in_flare_now, dtype=np.int64)))

    fwd_start = np.arange(1, n + 1)
    fwd_stop_90 = np.searchsorted(t, t + WATCH_DAYS, side="right")

    target_watch_90d = ((cum_flare[fwd_stop_90] - cum_flare[fwd_start]) >= MIN_FLARE_OBSERVATIONS).astype(np.int8)

    target_trigger_onset_45d = np.zeros(n, dtype=np.int8)
    if valid_onset_mjds.size:
        idx_after_t = np.searchsorted(valid_onset_mjds, t, side="right")
        idx_by_45d = np.searchsorted(valid_onset_mjds, t + TRIGGER_DAYS, side="right")
        target_trigger_onset_45d = (idx_by_45d > idx_after_t).astype(np.int8)

    obs["in_flare_now"] = in_flare_now
    obs[WATCH_TARGET] = target_watch_90d
    obs[TRIGGER_TARGET] = target_trigger_onset_45d
    obs[ONSET_TARGET] = onset_90d
    obs["target_flare_90d"] = target_watch_90d

    # 7. Drop right-censored tail rows (<90d before end of series) and apply leakage-free split
    train = t < train_end_mjd - WATCH_DAYS
    keep = (t <= t[-1] - WATCH_DAYS) & (train | (t >= train_end_mjd))
    result = obs.loc[keep].copy()
    result["split"] = np.where(train[keep], "train", "test")
    for name, values in history_features(obs, t[keep]).items():
        result[name] = values
    return result


def build_source(item, train_end_mjd):
    return build_source_features(*item, train_end_mjd)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input-csv", type=Path, default=Path("cleaned/cleaned_min300.csv"))
    ap.add_argument("--events-csv", type=Path, default=Path("cleaned/flares/events_bayesian-blocks.csv"))
    ap.add_argument("--out", type=Path, default=Path("cleaned/forecast_90d_dataset.csv"))
    ap.add_argument("--train-end-mjd", type=float, default=59910.0)
    ap.add_argument("--jobs", type=int, default=min(4, os.cpu_count() or 1),
                    help="parallel source builds (default: up to 4 CPUs)")
    args = ap.parse_args()
    if args.jobs < 1:
        ap.error("--jobs must be positive")

    obs_all = pd.read_csv(args.input_csv)
    events_all = pd.read_csv(args.events_csv)
    events_by_src = dict(tuple(events_all.groupby("source", sort=False)))

    empty_events = pd.DataFrame(columns=["start_MJD", "end_MJD"])
    items = ((group, events_by_src.get(source, empty_events))
             for source, group in obs_all.groupby("source", sort=False))
    build = partial(build_source, train_end_mjd=args.train_end_mjd)
    with Pool(args.jobs) if args.jobs > 1 else nullcontext() as pool:
        ordered_map = pool.imap if pool else map
        frames = []
        for frame in ordered_map(build, items):
            frames.append(frame)
            if len(frames) % 25 == 0:
                print(f"Built {len(frames)} source datasets", flush=True)

    dataset = pd.concat(frames, ignore_index=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    dataset.to_csv(args.out, index=False, float_format="%.6g")

    quiet = dataset[dataset["in_flare_now"] == 0]
    train_n = (dataset["split"] == "train").sum()
    test_n = (dataset["split"] == "test").sum()
    print(f"Saved {len(dataset):,} rows ({train_n:,} train, {test_n:,} test) to {args.out}")
    print(
        f"Quiescent positive rates -> WATCH (90d): {quiet['target_watch_90d'].mean()*100:.2f}% | "
        f"TRIGGER (45d onset): {quiet['target_trigger_onset_45d'].mean()*100:.2f}%"
    )


if __name__ == "__main__":
    main()