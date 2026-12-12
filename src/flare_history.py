from types import SimpleNamespace

import numpy as np

if __package__:
    from .classify_flares import (
        DEFAULT_GAP_DAYS, DEFAULT_MERGE_DAYS, DEFAULT_MIN_DAYS, DEFAULT_QUANTILE,
        DEFAULT_QUIET_FRACTION, DEFAULT_SIGMA_MULTIPLIER, TIME_TOL, coverage,
        flare_events, threshold,
    )
    from .segment_light_curves import BAYESIAN_BLOCKS_P0, segment
else:
    from classify_flares import (
        DEFAULT_GAP_DAYS, DEFAULT_MERGE_DAYS, DEFAULT_MIN_DAYS, DEFAULT_QUANTILE,
        DEFAULT_QUIET_FRACTION, DEFAULT_SIGMA_MULTIPLIER, TIME_TOL, coverage,
        flare_events, threshold,
    )
    from segment_light_curves import BAYESIAN_BLOCKS_P0, segment

REFIT_DAYS = 15.0
DUTY_WINDOWS = (180, 365)
SETTINGS = SimpleNamespace(p0=BAYESIAN_BLOCKS_P0)


def completed_events(time, flux, error, cutoff):
    """Fit the supplied prefix and return intervals whose ends have been observed."""
    if len(time) < 2:
        return np.empty((0, 2))
    segments = segment("bayesian-blocks", time, flux, error, SETTINGS)
    lines = np.array([(start, end, level, 0.) for start, end, _, _, level, _, _ in segments])
    level = threshold(np.sort(flux), DEFAULT_QUANTILE, DEFAULT_QUIET_FRACTION,
                      DEFAULT_SIGMA_MULTIPLIER)
    covered = coverage(time, -np.inf, cutoff, DEFAULT_GAP_DAYS)
    events = flare_events(lines, level, covered, DEFAULT_MIN_DAYS, DEFAULT_MERGE_DAYS)
    # An event clipped by a coverage gap has no observed end. At the newest
    # boundary, also allow the merger window to elapse in observed data.
    coverage_ends = np.asarray(covered)[:, 1]
    completed = [(start, end) for start, end in events
                 if end + DEFAULT_MERGE_DAYS <= time[-1] + TIME_TOL
                 and not np.any(np.abs(coverage_ends - end) <= TIME_TOL)]
    return np.asarray(completed, dtype=float).reshape(-1, 2)


def history_features(obs, origins):
    """Compute history at sorted origins using the latest source-specific refit."""
    time, flux, error = obs[["time_MJD", "flux", "flux_error"]].to_numpy(dtype=float).T
    valid = np.isfinite(time) & np.isfinite(flux) & np.isfinite(error) & (flux > 0) & (error > 0)
    time, flux, error = time[valid], flux[valid], error[valid]
    count = np.zeros(len(origins), dtype=np.int32)
    since = np.full(len(origins), np.nan)
    phase = np.zeros(len(origins))
    duty = {days: np.zeros(len(origins)) for days in DUTY_WINDOWS}
    rate = np.zeros(len(origins))
    if len(time) and len(origins):
        refit = time[0] + REFIT_DAYS * np.floor((origins - time[0]) / REFIT_DAYS)
        fresh = np.r_[0, np.flatnonzero(np.diff(refit)) + 1, len(origins)]
        stops = np.searchsorted(time, refit[fresh[:-1]], side="left")
        last_stop = -1
        for lo, hi, stop in zip(fresh[:-1], fresh[1:], stops):
            if stop != last_stop:
                events = completed_events(time[:stop], flux[:stop], error[:stop], refit[lo])
                last_stop = stop
            if not len(events):
                continue
            start, end = events.T
            count[lo:hi] = len(end)
            since[lo:hi] = origins[lo:hi] - end[-1]
            if len(start) >= 2:
                phase[lo:hi] = np.minimum(since[lo:hi] / np.median(np.diff(start)), 5.0)
            # Count observed centres inside the completed events, never between them.
            flare_bin_indices = np.concatenate([
                np.arange(i, j) for i, j in zip(np.searchsorted(time, start),
                                                 np.searchsorted(time, end, side="right"))
            ])
            for days in DUTY_WINDOWS:
                lower = np.searchsorted(time, origins[lo:hi] - days)
                upper = np.searchsorted(time, origins[lo:hi], side="right")
                active = np.searchsorted(flare_bin_indices, upper) - np.searchsorted(flare_bin_indices, lower)
                duty[days][lo:hi] = active / np.maximum(upper - lower, 1)
        rate = count / np.maximum((origins - time[0]) / 365.25, .5)
    return {"n_past_flares": count, "days_since_last_flare": since, "interflare_phase": phase, "past_flares_per_year": rate,
            **{f"flare_duty_cycle_{days}d": values for days, values in duty.items()}}
