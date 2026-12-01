"""Pooled and empirical-Bayes source prevalence for a new onset in (t, t+90].

From the checkout: python -B src/models/train_climatology.py --output-dir /tmp/lat-run
Quick run: python -B src/models/train_climatology.py --smoke --output-dir /tmp/lat-smoke
Use outputs/ inside the checkout or an external directory. Each model subdirectory must be new.
"""
import argparse
import json
import os
import sys
from pathlib import Path

try:
    import numpy as np
    import pandas as pd
    from sklearn.metrics import average_precision_score, roc_auc_score
except ImportError as exc:
    raise SystemExit(f"Install numpy, pandas and scikit-learn in this Python environment: {exc}")

ROOT = Path(__file__).resolve().parents[2]
T, Y, S = "time_MJD", "target_flare_90d", "source"
WINDOW = 90
LEGACY_FEATURES = ["log_flux_norm", "snr", "is_imputed_int", "days_since_last_det",
            *[f"{kind}_{days}d" for days in (15, 30, 90)
              for kind in ("flux_norm_mean", "flux_norm_max", "flux_norm_std",
                           "det_frac", "flux_trend")], "flux_ratio_15d_to_90d"]
FEATURES = [name.replace("det_frac_", "n_obs_") for name in LEGACY_FEATURES
            if name not in ("is_imputed_int", "days_since_last_det")]
PROVENANCE = (
    "Repository cleaner: per-source F_q is the median of the lowest 30% of cleaned "
    "pre-59910 fluxes (at least 30 rows). Flux and uncertainty are divided by F_q. "
    "{cleaning} The supplied F_q can include dates after inner validation origins; "
    "inner validation is conditional on this preprocessing."
)


def save(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False, default=lambda x: x.item()) + "\n")


def load_data(path, features):
    cols = [S, T, Y, "split", *features]
    d = pd.read_csv(path, usecols=cols, dtype={S: str})
    if d[[S, T, Y, "split"]].isna().any().any() or d.duplicated([S, T]).any():
        raise ValueError("Missing key, split or label, or duplicate source/time origin")
    if not d[Y].isin([0, 1]).all() or not np.isfinite(d[T]).all():
        raise ValueError("Expected finite bin centres and binary target_flare_90d")
    train, test = d.split.eq("train"), d.split.eq("test")
    if not (train.any() and test.any() and ((train & (d[T] < 59820)) |
                                             (test & (d[T] >= 59910))).all()):
        raise ValueError("Expected train before 59820 and test from 59910, with purge removed")
    for col in features:
        d[col] = pd.to_numeric(d[col], errors="raise").replace([np.inf, -np.inf], np.nan)
    if "is_imputed_int" in features and not d.is_imputed_int.dropna().isin([0, 1]).all():
        raise ValueError("Expected a binary imputation indicator")
    d = d.sort_values([S, T]).reset_index(drop=True)
    audit = {split: {"rows": len(g), "sources": g[S].nunique(), "prevalence": g[Y].mean(),
                     "date_range": [g[T].min(), g[T].max()],
                     "missing_counts": g.isna().sum().to_dict()} for split, g in d.groupby("split")}
    return d, audit


def first_delay(times, starts):
    """Infinity denotes no subsequent event. An onset at the origin is excluded."""
    extended = np.r_[starts, np.inf]
    return extended[np.searchsorted(starts, times, side="right")] - times


def catalogue(d, path):
    """Verify independently by source and catalogue period, including explicit zero counts."""
    delays = pd.Series(np.nan, index=d.index)
    diagnostics = {}
    try:
        events = pd.read_csv(path, dtype={S: str})
        if "method" in events and not events.method.eq("bayesian-blocks").all():
            raise ValueError("expected Bayesian Blocks events")
        if path.name.startswith("events_") and path.name != "events_bayesian-blocks.csv":
            raise ValueError("expected Bayesian Blocks events")
        events = events.copy()
        starts = pd.to_numeric(events.start_MJD, errors="raise")
        if not np.isfinite(starts).all() or events[S].isna().any() or events.duplicated([S, "start_MJD"]).any():
            raise ValueError("missing or duplicate catalogue key")
        events["start_MJD"] = starts
        # A held-out block can start precisely at the partition boundary.
        period = np.where(starts < 59910, "training", "held_out")
        if "period" in events and not (events.period == period).all():
            raise ValueError("event period conflicts with start_MJD")
        events["period"] = period
        groups = {k: np.sort(g.start_MJD.to_numpy()) for k, g in events.groupby([S, "period"])}
        evidence = {}
        sidecar = path.with_name("sensitivity.csv")
        if sidecar.exists():
            counts = pd.read_csv(sidecar, dtype={S: str})
            for row in counts[(counts.method == "bayesian-blocks") &
                              (counts.scenario == "configured")].itertuples():
                key = (row.source, row.period)
                if key in evidence:
                    raise ValueError("duplicate configured coverage record")
                count = row.event_count
                if not np.isfinite(count) or count < 0 or count != int(count):
                    raise ValueError("invalid configured event count")
                evidence[key] = int(count)
                if hasattr(row, "onset_MJD"):
                    listed = [] if pd.isna(row.onset_MJD) else str(row.onset_MJD).split("|")
                    expected = np.sort(np.asarray(listed, dtype=float))
                    actual = groups.get(key, np.array([]))
                    if len(actual) != len(expected) or not np.allclose(actual, expected, atol=1e-6, rtol=0):
                        evidence[key] = -1
        verified = {}
        for (source, split), g in d.groupby([S, "split"]):
            key = (source, "training" if split == "train" else "held_out")
            onsets = groups.get(key, np.array([]))
            count = evidence.get(key)
            if count is not None and count != len(onsets):
                status = "catalogue/coverage record mismatch"
            elif not len(onsets) and count is None:
                status = "unknown coverage"
            else:
                delay = first_delay(g[T].to_numpy(), onsets)
                if np.array_equal(delay <= WINDOW, g[Y]):
                    status = "verified" if len(onsets) else "confirmed zero events"
                    delays.loc[g.index] = delay
                    verified[(source, split)] = onsets
                else:
                    status = f"binary mismatch at {int(((delay <= WINDOW) != g[Y]).sum())} origins"
            diagnostics.setdefault(source, {})[split] = status
        return delays, verified, diagnostics
    except (OSError, ValueError, KeyError, AttributeError, TypeError) as exc:
        return delays * np.nan, {}, {"unavailable": str(exc)}


def partitions(d, seed):
    dev = d[d.split == "train"]
    test = d[d.split == "test"]
    common = sorted(set(dev[S]) & set(test[S]))
    if len(common) < 2:
        raise ValueError("Need at least two sources with both train and test origins")
    hold = set(np.random.default_rng(seed).choice(common, max(1, len(common)//5), replace=False))
    for name in ("known", "heldout"):
        pool = dev if name == "known" else dev[~dev[S].isin(hold)]
        dates = np.sort(pool[T].unique())
        v1, v2, cal = dates[(np.array([.5, .65, .8]) * len(dates)).astype(int)]
        final = pool[pool[T] + WINDOW < cal]
        calibration = pool[pool[T] >= cal]
        folds = []
        for start, end in ((v1, v2), (v2, cal)):
            fit = pool[pool[T] + WINDOW < start]
            val = pool[(pool[T] >= start) & (pool[T] + WINDOW < end)]
            if fit.empty or val.empty:
                raise ValueError("Insufficient development dates for two purged chronological folds")
            folds.append((fit, val))
        sources = set(final[S]) if name == "known" else hold
        evaluation = test[test[S].isin(sources)]
        if evaluation.empty or calibration[T].max() + WINDOW >= evaluation[T].min():
            raise ValueError("Invalid outer evaluation boundary or empty test set")
        yield name, folds, final, calibration, evaluation


def climate(stats, pooled, origins, strength):
    rates = (stats["sum"] + strength * pooled) / (stats["count"] + strength)
    return origins[S].map(rates).fillna(pooled).to_numpy()


def brier(y, p):
    return float(np.mean((np.asarray(y) - p)**2))


def metrics(y, p, ref, weights=None):
    avg = lambda a: float(np.average(a, weights=weights))
    bs, baseline = avg((y-p)**2), avg((y-ref)**2)
    safe = np.clip(p, 1e-15, 1-1e-15)
    return {"brier": bs, "brier_skill": 1-bs/baseline if baseline else None,
            "log_loss": -avg(y*np.log(safe) + (1-y)*np.log1p(-safe)),
            "average_precision": float(average_precision_score(y, p, sample_weight=weights)) if y.any() else None,
            "prevalence": avg(y), "roc_auc": float(roc_auc_score(y, p, sample_weight=weights))
            if np.unique(y).size == 2 else None}


def uncertainty(test, p, ref, seed, draws):
    # Paired cluster bootstrap: identical source multiplicities for both losses.
    losses = pd.DataFrame({S: test[S], "model": (test[Y]-p)**2, "ref": (test[Y]-ref)**2})
    groups = losses.groupby(S)
    sizes = groups.size().to_numpy()
    sums = groups[["model", "ref"]].sum().to_numpy()
    rng = np.random.default_rng(seed)
    samples = np.empty((draws, 3))
    batch_size = max(1, 65536 // len(sizes))
    for first in range(0, draws, batch_size):
        batch = samples[first:first + batch_size]
        idx = rng.integers(len(sizes), size=(len(batch), len(sizes)))
        m, r = (sums[idx].sum(axis=1) / sizes[idx].sum(axis=1)[:, None]).T
        batch[:, 0] = m
        batch[:, 1] = m - r
        batch[:, 2] = 1 - np.divide(m, r, out=np.full_like(m, np.nan), where=r != 0)
    intervals = {}
    for key, col in zip(("brier", "paired_brier_difference", "paired_brier_skill"), samples.T):
        valid = col[np.isfinite(col)]
        intervals[key] = np.quantile(valid, [.025, .975]).tolist() if len(valid) and len(sizes)>1 else None
    return intervals


def reliability(test, p, directory, name):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    bins = np.minimum((p*10).astype(int), 9)
    table = pd.DataFrame({"bin": bins, "p": p, "y": test[Y]}).groupby("bin").agg(
        count=("p", "size"), predicted=("p", "mean"), observed=("y", "mean")).reindex(range(10))
    table["count"] = table["count"].fillna(0).astype(int)
    table.to_csv(directory / f"{name}_reliability.csv")
    fig, (ax, hist) = plt.subplots(2, 1, sharex=True, height_ratios=[3, 1], layout="constrained")
    ax.plot([0, 1], [0, 1], "--", color="gray")
    ax.plot(table.predicted, table.observed, "o-")
    ax.set(ylabel="Observed onset fraction", ylim=(0, 1), title=name)
    hist.bar((np.arange(10)+.5)/10, table["count"], width=.095)
    for i, n in enumerate(table["count"]):
        hist.text((i+.5)/10, n, str(n), ha="center", va="bottom", fontsize=7)
    hist.set(xlabel="Predicted 90-day probability", ylabel="Origins", xlim=(0, 1))
    fig.savefig(directory / f"{name}_reliability.png")
    plt.close(fig)


def alert_data(origins, probabilities, verified):
    records = []
    for (source, split), g in origins.assign(prob=probabilities).groupby([S, "split"]):
        if (source, split) not in verified:
            continue
        t = g[T].to_numpy()
        onsets = verified[source, split]
        # An eligible onset lies in the union of monitored (t,t+90] windows.
        before = np.searchsorted(t, onsets, side="left") - 1
        eligible = onsets[(before >= 0) & (onsets-t[before] <= WINDOW)]
        exposure = WINDOW + np.minimum(np.diff(t), WINDOW).sum()
        records.append((t, g.prob.to_numpy(), eligible, exposure))
    return records


def episodes(records, threshold):
    leads, total, alerts, days = [], 0, 0, 0.
    for t, p, onsets, exposure in records:
        above = p >= threshold
        crossings = t[above & np.r_[True, (~above[:-1]) | (np.diff(t) > WINDOW)]]
        cursor = 0
        for origin in crossings:
            cursor = max(cursor, np.searchsorted(onsets, origin, side="right"))
            if cursor < len(onsets) and onsets[cursor] <= origin + WINDOW:
                leads.append(float(onsets[cursor]-origin))
                cursor += 1
        total += len(onsets)
        alerts += len(crossings)
        days += exposure
    return {"sources": len(records), "monitored_source_years": days/365.25,
            "eligible_onsets": total, "distinct_onsets_warned": len(leads), "episodes": alerts,
            "false_alerts_per_source_year": (alerts-len(leads))/(days/365.25) if days else None,
            "lead_days": leads, "fraction_warned_7d": sum(v >= 7 for v in leads)/total if total else None}


def choose_threshold(cal, cp, verified, budget):
    records = alert_data(cal, cp, verified)
    if not records:
        return {"unavailable": "No verified calibration catalogue coverage"}
    candidates = np.unique(np.r_[np.quantile(cp, np.linspace(0, 1, 51)), np.nextafter(1., 2.)])
    choices = []
    for threshold in candidates:
        stats = episodes(records, threshold)
        rate = stats["false_alerts_per_source_year"]
        if rate <= budget:
            choices.append((stats["distinct_onsets_warned"], -rate, threshold))
    threshold = max(choices)[2]
    return {"threshold": threshold, "budget_false_alerts_per_source_year": budget,
            "calibration": episodes(records, threshold)}


def calibrate(raw, scale):
    # Scaling cumulative hazard preserves the survival-product interpretation.
    with np.errstate(divide="ignore"):
        return -np.expm1(scale*np.log1p(-np.clip(raw, 0, 1)))


def bounds(g):
    return {"first": g[T].min(), "last": g[T].max(), "rows": len(g), "sources": g[S].nunique()}


def run(model, features=(), fit_model=None, description=__doc__, legacy_features=None):
    parser = argparse.ArgumentParser(description=description, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input-csv", type=Path, default=Path("cleaned/forecast_90d_dataset.csv"))
    parser.add_argument("--events-csv", type=Path, default=Path("cleaned/flares/events_bayesian-blocks.csv"))
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--smoke", action="store_true", help="Short fitting schedules and 20 bootstrap draws")
    parser.add_argument("--alert-budget", type=float, default=1., help="Maximum calibration false episodes/source-year")
    args = parser.parse_args()
    out = args.output_dir.resolve()
    if any(path.is_relative_to(ROOT) and not path.is_relative_to(ROOT / "outputs")
           for path in (out, (out/model).resolve())):
        parser.error("Use outputs/ inside the checkout or an external --output-dir")
    if args.seed < 0 or not np.isfinite(args.alert_budget) or args.alert_budget < 0:
        parser.error("seed and alert budget must be nonnegative")
    try:
        header = pd.read_csv(args.input_csv, nrows=0).columns
        legacy = "is_imputed_int" in header and "n_obs_30d" not in header
        if legacy and legacy_features is not None:
            features = legacy_features
        if legacy:
            cleaning = ("For TS < 4, flux and error use half the minimum valid pre-59910 detection "
                        "flux, falling back to all valid detections if needed.")
        else:
            cleaning = "The current cleaner drops TS < 4 and invalid detections; no flux bins are imputed."
        provenance = PROVENANCE.format(cleaning=cleaning)
        d, audit = load_data(args.input_csv, features)
        delays, verified, diagnostics = catalogue(d, args.events_csv)
        print("CSV audit:", json.dumps(audit, default=lambda x: x.item()), flush=True)
        print(provenance, flush=True)
        if delays.isna().any():
            print(f"Catalogue timing unavailable for {delays.isna().sum()} origins. "
                  f"{diagnostics.get('unavailable', 'See source/period statuses in manifest.')}", file=sys.stderr)
        directory = out/model
        directory.mkdir(parents=True, exist_ok=False)
        os.environ.setdefault("MPLCONFIGDIR", str(directory / "matplotlib"))
        save(directory/"manifest.json", {"model": model, "input": str(args.input_csv.resolve()),
             "events": str(args.events_csv.resolve()), "seed": args.seed, "smoke": args.smoke,
             "features": list(features), "csv_audit": audit, "provenance": provenance,
             "catalogue": diagnostics, "alert_exposure": "Union of eligible 90-day forecast windows per source"})
        for name, folds, fit, cal, test in partitions(d, args.seed):
            dest = directory/name
            dest.mkdir()
            if model == "discrete_hazard":
                for block in (fit, cal, test, *[v for _, v in folds]):
                    if delays.loc[block.index].isna().any():
                        raise ValueError(f"Hazard needs verified catalogue coverage for all used origins; see {directory}/manifest.json")
            fold_stats = [(f.groupby(S)[Y].agg(["sum", "count"]), f[Y].mean(), v) for f, v in folds]
            trials = {k: np.mean([brier(v[Y], climate(stats, rate, v, k)) for stats, rate, v in fold_stats])
                      for k in (1, 10, 50, 200, 1000)}
            k = min(trials, key=trials.get)
            pooled = float(fit[Y].mean())
            train_stats = fit.groupby(S)[Y].agg(["sum", "count"])
            train_stats["shrunk_probability"] = (train_stats["sum"] + k*pooled)/(train_stats["count"] + k)
            train_stats.to_csv(dest/"climatology.csv")
            cal_predictions = {"climatology": climate(train_stats, pooled, cal, k), "pooled": np.full(len(cal), pooled)}
            choice = {}
            if fit_model:
                predict, choice = fit_model(d, folds, fit, delays, args, dest, features)
                raw = predict(cal)
                scales = (1., .5, .75, 1.25, 1.5, 2.)
                scale = min(scales, key=lambda s: brier(cal[Y], calibrate(raw, s)))
                choice["cumulative_hazard_scale"] = scale
                cal_predictions[model] = calibrate(raw, scale)
            alerts = {label: choose_threshold(cal, cp, verified, args.alert_budget)
                      for label, cp in cal_predictions.items()}

            # Every model, calibration parameter and decision threshold is now fixed.
            ref = climate(train_stats, pooled, test, k)
            outputs = {"climatology": ref, "pooled": np.full(len(test), pooled)}
            if fit_model:
                outputs[model] = calibrate(predict(test), scale)
            pred = test[[S, T, Y]].copy()
            results = {}
            y = test[Y].to_numpy()
            weights = 1/test.groupby(S)[S].transform("size").to_numpy()
            for label, tp in outputs.items():
                if "threshold" in alerts[label]:
                    records = alert_data(test, tp, verified)
                    alerts[label]["test"] = episodes(records, alerts[label]["threshold"]) if records else {
                        "unavailable": "No verified test catalogue coverage"}
                pred[label] = tp
                results[label] = {"pooled": metrics(y, tp, ref), "source_balanced": metrics(y, tp, ref, weights),
                                  "source_bootstrap_95": uncertainty(test, tp, ref, args.seed, 20 if args.smoke else 1000),
                                  "alerts": alerts[label]}
                reliability(test, tp, dest, label)
            pred.to_csv(dest/"predictions.csv", index=False)
            save(dest/"metrics.json", results)
            save(dest/"experiment.json", {"selection": choice, "shrinkage": k, "pooled_prevalence": pooled, "validation_brier_by_shrinkage": trials,
                 "fit": bounds(fit), "calibration": bounds(cal), "test": bounds(test),
                 "folds": [[bounds(f), bounds(v)] for f, v in folds], "test_sources": sorted(test[S].unique()),
                 "reference": "validation-selected source-shrunk climatology; pooled for unseen sources"})
            print(f"{name}: {len(test)} test origins, {model} Brier {results[model]['pooled']['brier']:.5f}", flush=True)
    except ImportError as exc:
        parser.exit(2, f"Missing dependency: {exc}. Install the named package in this Python environment.\n")
    except (OSError, ValueError) as exc:
        parser.exit(2, f"{model}: {exc}\n")


if __name__ == "__main__":
    run("climatology")

