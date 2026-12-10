"""Combined 45-day + 90-day Quiescent XGBoost Early-Warning Flare Forecaster.

Trains two quiescent-only (in_flare_now == 0) XGBoost models:
  1. Short-horizon (45d): detects imminent flare onset ramps.
  2. Long-horizon (90d): detects early medium-term build-up.

Combines their out-of-fold probabilities via a calibrated Logistic Regression meta-stacker
on [P_45, P_90, P_45 - P_90] and enforces a post-flare cool-down filter
(`days_since_last_flare >= cooldown_days`) so inter-episode dips inside an ongoing
outburst do not trigger false "pre-flare" alerts.
"""
import argparse
from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    classification_report,
    fbeta_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GroupKFold, GridSearchCV, cross_val_predict

if __package__:
    from .train_climatology import HISTORY_FEATURES
else:
    from train_climatology import HISTORY_FEATURES

try:
    from xgboost import XGBClassifier
    HAS_XGBOOST = True
except ImportError:
    HAS_XGBOOST = False

FEATURE_COLS = [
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
    "flux_ratio_15d_to_90d",
    "flux_ratio_15d_to_30d",
    "peak_ratio_15d_to_90d",
    "flux_acceleration_15d_vs_90d",
    "log_flux_diff_15d",
    "cadence_ratio_15d_to_90d",
    "expanding_q70_ratio",
    "expanding_zscore",
    "z_flux_90d",
    "elevated_and_rising",
    "elevated_and_accelerating",
    *HISTORY_FEATURES,
    "flare_duty_cycle_180d",
]
HORIZON_LONG_DAYS = 90.0


def mjd_to_datetime(mjd: pd.Series) -> pd.Series:
    return pd.to_datetime(mjd + 2400000.5, unit="D", origin="julian")


def build_stacker_features(p45: np.ndarray, p90: np.ndarray) -> np.ndarray:
    """Create meta-features capturing short-term vs. long-term probability acceleration."""
    return np.column_stack([p45, p90, p45 - p90])


def find_optimal_threshold(y_true: np.ndarray, y_prob: np.ndarray, beta: float = 0.75) -> float:
    precision, recall, thresholds = precision_recall_curve(y_true, y_prob)
    b2 = beta ** 2
    denom = b2 * precision[:-1] + recall[:-1]
    fbeta = np.divide(
        (1.0 + b2) * precision[:-1] * recall[:-1],
        denom,
        out=np.zeros_like(thresholds),
        where=denom > 0,
    )
    return float(thresholds[np.argmax(fbeta)]) if len(thresholds) else 0.5


def apply_onset_alert_filter(
    df: pd.DataFrame,
    probs: np.ndarray,
    threshold: float,
    min_consecutive: int,
    cooldown_days: float,
) -> np.ndarray:
    """Trigger binary onset alert only when quiescent, past post-flare cooldown, and persistent."""
    is_quiet = (df["in_flare_now"].to_numpy(dtype=int) == 0) if "in_flare_now" in df.columns else np.ones(len(df), dtype=bool)
    past_cooldown = (
        (df["days_since_last_flare"].fillna(np.inf).to_numpy(dtype=float) >= cooldown_days)
        if "days_since_last_flare" in df.columns
        else np.ones(len(df), dtype=bool)
    )
    raw = ((probs >= threshold) & is_quiet & past_cooldown).astype(np.int8)
    if min_consecutive <= 1:
        return raw

    df_reset = df.reset_index(drop=True)
    out = np.zeros_like(raw)
    for _, idx in df_reset.groupby("source", sort=False).groups.items():
        pos = np.asarray(idx)
        order = np.argsort(df_reset.loc[pos, "time_MJD"].to_numpy())
        ordered_pos = pos[order]
        seq = pd.Series(raw[ordered_pos])
        sustained = seq.rolling(window=min_consecutive, min_periods=min_consecutive).min().fillna(0).to_numpy(dtype=np.int8)
        out[ordered_pos] = sustained
    return out


def evaluate_subset(name: str, y_true: np.ndarray, y_prob: np.ndarray, y_pred: np.ndarray, beta: float) -> dict:
    has_both = len(np.unique(y_true)) > 1
    return {
        "model_and_regime": name,
        "n_rows": int(len(y_true)),
        "positive_rate": float(y_true.mean()) if len(y_true) else np.nan,
        "roc_auc": float(roc_auc_score(y_true, y_prob)) if has_both else np.nan,
        "pr_auc": float(average_precision_score(y_true, y_prob)) if has_both else np.nan,
        "brier_score": float(brier_score_loss(y_true, y_prob)) if len(y_true) else np.nan,
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        f"f{beta:g}_score": float(fbeta_score(y_true, y_pred, beta=beta, zero_division=0)),
    }


def make_base_gbdt(use_xgb: bool):
    if use_xgb:
        clf = XGBClassifier(
            objective="binary:logistic",
            eval_metric="aucpr",
            tree_method="hist",
            n_estimators=350,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_lambda=5.0,
            random_state=42,
            n_jobs=-1,
        )
        grid = {"max_depth": [3, 5], "learning_rate": [0.03, 0.07], "min_child_weight": [15, 40]}
    else:
        clf = HistGradientBoostingClassifier(
            loss="log_loss",
            max_iter=350,
            l2_regularization=5.0,
            early_stopping=False,
            random_state=42,
        )
        grid = {"max_leaf_nodes": [15, 31], "learning_rate": [0.03, 0.07], "min_samples_leaf": [30, 80]}
    return clf, grid


def evaluate_event_level_early_warning(
    test_out: pd.DataFrame,
    events_df: pd.DataFrame,
    train_end_mjd: float,
    cooldown_days: float,
) -> tuple[dict, pd.DataFrame]:
    """Measure true onset detection & lead time for fresh flares separated by >= cooldown_days."""
    events_by_src = dict(tuple(events_df.groupby("source", sort=False)))
    episode_rows = []
    total_eligible_quiet_days = 0.0
    total_false_alert_bins = 0
    total_alerts = 0

    for src, grp in test_out.groupby("source", sort=False):
        grp = grp.sort_values("time_MJD").reset_index(drop=True)
        t = grp["time_MJD"].to_numpy(dtype=float)
        eligible = (grp["in_flare_now"].to_numpy(dtype=int) == 0) & (
            grp["days_since_last_flare"].fillna(np.inf).to_numpy(dtype=float) >= cooldown_days
        )
        alerts_mask = (grp["pred_label_combined"].to_numpy(dtype=int) == 1) & eligible
        y_true = grp["target_flare_90d"].to_numpy(dtype=int)

        if len(t) > 1:
            dt = np.diff(t, prepend=t[0])
            dt[0] = np.median(np.diff(t))
            total_eligible_quiet_days += float(dt[eligible].sum())

        total_alerts += int(alerts_mask.sum())
        total_false_alert_bins += int((alerts_mask & (y_true == 0)).sum())

        ev = events_by_src.get(src)
        if ev is None or ev.empty:
            continue

        ev = ev.sort_values("start_MJD").reset_index(drop=True)
        prev_end = np.r_[-np.inf, ev["end_MJD"].to_numpy(dtype=float)[:-1]]
        ev["gap_from_prev_episode"] = ev["start_MJD"].to_numpy(dtype=float) - prev_end

        # Focus on fresh flare onsets in test regime (not immediate sub-bursts < cooldown_days after previous end)
        test_ev = ev[(ev["start_MJD"] >= train_end_mjd) & (ev["gap_from_prev_episode"] >= cooldown_days)]
        for _, row in test_ev.iterrows():
            start_mjd = float(row["start_MJD"])
            end_mjd = float(row["end_MJD"])
            if int(np.sum((t >= start_mjd) & (t <= end_mjd))) < 2:
                continue

            pre_window = eligible & (t >= start_mjd - HORIZON_LONG_DAYS) & (t < start_mjd)
            pre_alerts = t[pre_window & alerts_mask]
            detected = len(pre_alerts) > 0
            lead_days = float(start_mjd - pre_alerts[0]) if detected else np.nan

            episode_rows.append({
                "source": src,
                "episode_start_MJD": start_mjd,
                "episode_end_MJD": end_mjd,
                "n_eligible_pre_bins": int(pre_window.sum()),
                "detected_pre_onset": detected,
                "first_warning_lead_days": lead_days,
                "n_pre_onset_alerts": int(len(pre_alerts)),
            })

    ep_df = pd.DataFrame(episode_rows)
    evaluable = ep_df[ep_df["n_eligible_pre_bins"] > 0] if not ep_df.empty else ep_df
    quiet_years = max(total_eligible_quiet_days / 365.25, 1e-6)

    summary = {
        "fresh_test_flare_episodes": int(len(evaluable)),
        "episodes_warned_before_onset": int(evaluable["detected_pre_onset"].sum()) if len(evaluable) else 0,
        "episode_onset_recall": float(evaluable["detected_pre_onset"].mean()) if len(evaluable) else np.nan,
        "median_lead_time_days": float(evaluable["first_warning_lead_days"].median()) if len(evaluable) else np.nan,
        "onset_alert_precision": float(1.0 - (total_false_alert_bins / total_alerts)) if total_alerts > 0 else np.nan,
        "false_alert_bins_per_quiet_source_year": float(total_false_alert_bins / quiet_years),
    }
    return summary, ep_df


def plot_combined_forecast(
    source_df: pd.DataFrame,
    thresh_combined: float,
    thresh_45: float,
    min_consecutive: int,
    cooldown_days: float,
    train_end_mjd: float,
    out_path: Path,
) -> None:
    """Plot flux + 45d/90d/combined probabilities + pre-onset alerts."""
    src = str(source_df["source"].iloc[0])
    df = source_df.sort_values("time_MJD").copy()
    dates = mjd_to_datetime(df["time_MJD"])
    cutoff_dt = pd.to_datetime(train_end_mjd + 2400000.5, unit="D", origin="julian")
    purge_dt = pd.to_datetime((train_end_mjd - 90.0) + 2400000.5, unit="D", origin="julian")

    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(13.5, 7.2), sharex=True, gridspec_kw={"height_ratios": [1.3, 1.05]}
    )

    # --- Top Panel ---
    yerr = df["flux_error_norm"] if "flux_error_norm" in df.columns else None
    ax1.errorbar(
        dates, df["flux_norm"], yerr=yerr, fmt=".", ms=3.5, lw=0.6, alpha=0.65,
        color="#1f77b4", label="Normalized flux (F / F_q)"
    )
    ax1.axhline(1.0, color="grey", ls="--", lw=0.8, label="Quiescent baseline (1.0)")

    target_pos = df["target_flare_90d"].to_numpy(dtype=int) == 1
    if target_pos.any():
        ax1.scatter(dates[target_pos], np.full(target_pos.sum(), -0.45), color="#d62728", s=10, marker="o",
                    label="Flare in next 90d (target_flare_90d = 1)")

    active = df["in_flare_now"].to_numpy(dtype=int) == 1
    if active.any():
        ax1.scatter(dates[active], np.full(active.sum(), -1.05), color="#9467bd", s=10, marker="s",
                    label="Active flare now (in_flare_now = 1)")

    ax1.set_ylabel("Flux / Quiescent Flux")
    ax1.set_title(f"{src} — Combined 45d + 90d Quiescent Early-Warning Forecast")
    ax1.grid(True, alpha=0.25)

    # --- Bottom Panel ---
    ax2.plot(dates, df["pred_prob_90d"], color="#1f77b4", lw=0.95, alpha=0.75, label="P(flare in 90d)")
    ax2.plot(dates, df["pred_prob_45d"], color="#e377c2", lw=0.95, alpha=0.80, label="P(flare in 45d)")
    ax2.plot(dates, df["pred_prob_combined"], color="#111111", lw=1.25, label="Combined stacked P(onset)")
    ax2.axhline(thresh_combined, color="#ff7f0e", ls="--", lw=1.1, label=f"Combined threshold ({thresh_combined:.2f})")

    y_true = df["target_flare_90d"].to_numpy(dtype=int)
    for dt, flag in zip(dates, y_true):
        if flag == 1:
            ax2.axvspan(dt - pd.Timedelta(days=1.5), dt + pd.Timedelta(days=1.5), color="#d62728", alpha=0.13, lw=0)
    ax2.fill_between([], [], [], color="#d62728", alpha=0.25, label="True 90d target window")

    # Tier 1: Combined Watch Alert (90d + 45d stacker above threshold, outside cooldown)
    watch = df["pred_label_combined"].to_numpy(dtype=int) == 1
    imminent = watch & (df["pred_prob_45d"].to_numpy() >= thresh_45)
    watch_only = watch & (~imminent)

    if watch_only.any():
        ax2.scatter(
            dates[watch_only], df.loc[watch_only, "pred_prob_combined"],
            color="#2ca02c", s=16, zorder=4,
            label=f"Early watch alert (quiet, >={cooldown_days:.0f}d cooldown, >={min_consecutive} bins)"
        )
    if imminent.any():
        ax2.scatter(
            dates[imminent], df.loc[imminent, "pred_prob_combined"],
            color="#d62728", edgecolors="#111111", linewidths=0.5, s=26, zorder=5,
            label="Imminent onset alert (45d + 90d high)"
        )

    ax2.set_ylim(-0.05, 1.05)
    ax2.set_ylabel("Flare Probability")
    ax2.set_xlabel("Date")
    ax2.grid(True, alpha=0.25)

    for ax in (ax1, ax2):
        ax.axvspan(purge_dt, cutoff_dt, color="#888888", alpha=0.18, label="90d purge gap (excluded)")
        ax.axvline(cutoff_dt, color="#000000", ls=":", lw=1.3, label="Test regime start (MJD 59910)")

    for ax in (ax1, ax2):
        handles, labels = ax.get_legend_handles_labels()
        by_label = dict(zip(labels, handles))
        ax.legend(by_label.values(), by_label.keys(), loc="upper left", fontsize=7.8, frameon=True, ncol=2)

    ax2.xaxis.set_major_locator(mdates.YearLocator(1))
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    plt.xticks(rotation=45)
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=250)
    plt.close(fig)
    print(f"Saved combined timeline plot -> {out_path}")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", type=Path, default=Path("cleaned/forecast_90d_dataset.csv"))
    ap.add_argument("--events-csv", type=Path, default=Path("cleaned/flares/events_bayesian-blocks.csv"))
    ap.add_argument("--out-dir", type=Path, default=Path("results/combined_45d_90d"))
    ap.add_argument("--plot-source", type=str, default="4FGL_J1048.4+7143")
    ap.add_argument("--train-end-mjd", type=float, default=59910.0)
    ap.add_argument("--beta", type=float, default=0.75, help="F_beta weight for threshold selection")
    ap.add_argument("--min-consecutive-alerts", type=int, default=2)
    ap.add_argument("--cooldown-days", type=float, default=30.0,
                    help="Minimum days after last flare before firing a new-onset alert (default: 30)")
    ap.add_argument("--backend", choices=["auto", "xgboost", "histgb"], default="auto")
    ap.add_argument("--cv-folds", type=int, default=5)
    args = ap.parse_args()

    df = pd.read_csv(args.dataset).replace([np.inf, -np.inf], np.nan)
    if "target_flare_45d" not in df and "target_trigger_onset_45d" in df:
        df["target_flare_45d"] = df["target_trigger_onset_45d"]
    if "target_flare_45d" not in df.columns:
        raise ValueError("target_flare_45d not found. Re-run `python src/build_forecast_dataset.py` first.")

    features = [c for c in FEATURE_COLS if c in df.columns]

    # 1. Strict temporal split; train strictly on quiescent rows (in_flare_now == 0)
    train_quiet = df[(df["split"] == "train") & (df["in_flare_now"] == 0)].copy().reset_index(drop=True)
    test_df = df[df["split"] == "test"].copy().reset_index(drop=True)

    X_train = train_quiet[features]
    y_train_45 = train_quiet["target_flare_45d"].to_numpy(dtype=int)
    y_train_90 = train_quiet["target_flare_90d"].to_numpy(dtype=int)
    groups_train = train_quiet["source"].to_numpy()

    X_test = test_df[features]
    y_test_45 = test_df["target_flare_45d"].to_numpy(dtype=int)
    y_test_90 = test_df["target_flare_90d"].to_numpy(dtype=int)

    use_xgb = (args.backend == "xgboost") or (args.backend == "auto" and HAS_XGBOOST)
    if args.backend == "xgboost" and not HAS_XGBOOST:
        raise ImportError("xgboost is not installed. Run `pip install xgboost` or pass `--backend histgb`.")

    n_splits = min(args.cv_folds, train_quiet["source"].nunique())
    cv = GroupKFold(n_splits=n_splits)

    # 2. Tune & fit 45-day short-horizon model on quiescent rows
    print(f"Tuning 45-day horizon model on {len(train_quiet):,} quiescent rows...")
    clf45, grid45 = make_base_gbdt(use_xgb)
    search45 = GridSearchCV(clf45, grid45, scoring="average_precision", cv=cv, n_jobs=-1, refit=True)
    search45.fit(X_train, y_train_45, groups=groups_train)
    model_45 = search45.best_estimator_
    oof_p45 = cross_val_predict(model_45, X_train, y_train_45, groups=groups_train, cv=cv, method="predict_proba", n_jobs=-1)[:, 1]
    thresh_45 = find_optimal_threshold(y_train_45, oof_p45, beta=args.beta)

    # 3. Tune & fit 90-day long-horizon model on quiescent rows
    print(f"Tuning 90-day horizon model on {len(train_quiet):,} quiescent rows...")
    clf90, grid90 = make_base_gbdt(use_xgb)
    search90 = GridSearchCV(clf90, grid90, scoring="average_precision", cv=cv, n_jobs=-1, refit=True)
    search90.fit(X_train, y_train_90, groups=groups_train)
    model_90 = search90.best_estimator_
    oof_p90 = cross_val_predict(model_90, X_train, y_train_90, groups=groups_train, cv=cv, method="predict_proba", n_jobs=-1)[:, 1]
    thresh_90 = find_optimal_threshold(y_train_90, oof_p90, beta=args.beta)

    # 4. Meta-stacker combining [P_45, P_90, P_45 - P_90] trained on out-of-fold predictions
    meta_X_train = build_stacker_features(oof_p45, oof_p90)
    meta_clf = LogisticRegression(l1_ratio=0.0, C=1.0, random_state=42)
    oof_p_comb = cross_val_predict(meta_clf, meta_X_train, y_train_90, groups=groups_train, cv=cv, method="predict_proba")[:, 1]
    meta_clf.fit(meta_X_train, y_train_90)
    thresh_comb = find_optimal_threshold(y_train_90, oof_p_comb, beta=args.beta)

    # 5. Predict on held-out test regime
    test_p45 = model_45.predict_proba(X_test)[:, 1]
    test_p90 = model_90.predict_proba(X_test)[:, 1]
    test_p_comb = meta_clf.predict_proba(build_stacker_features(test_p45, test_p90))[:, 1]

    pred_45 = apply_onset_alert_filter(test_df, test_p45, thresh_45, args.min_consecutive_alerts, args.cooldown_days)
    pred_90 = apply_onset_alert_filter(test_df, test_p90, thresh_90, args.min_consecutive_alerts, args.cooldown_days)
    pred_comb = apply_onset_alert_filter(test_df, test_p_comb, thresh_comb, args.min_consecutive_alerts, args.cooldown_days)

    quiet_mask = test_df["in_flare_now"].to_numpy(dtype=int) == 0
    fresh_quiet_mask = quiet_mask & (test_df["days_since_last_flare"].fillna(np.inf).to_numpy() >= args.cooldown_days)

    metrics_df = pd.DataFrame([
        evaluate_subset("45d_only | test_quiescent_all", y_test_45[quiet_mask], test_p45[quiet_mask], pred_45[quiet_mask], args.beta),
        evaluate_subset("90d_only | test_quiescent_all", y_test_90[quiet_mask], test_p90[quiet_mask], pred_90[quiet_mask], args.beta),
        evaluate_subset("COMBINED_45+90 | test_quiescent_all", y_test_90[quiet_mask], test_p_comb[quiet_mask], pred_comb[quiet_mask], args.beta),
        evaluate_subset(f"COMBINED_45+90 | fresh_onset (>={args.cooldown_days:.0f}d cooldown)", y_test_90[fresh_quiet_mask], test_p_comb[fresh_quiet_mask], pred_comb[fresh_quiet_mask], args.beta),
    ])

    test_out = test_df[["source", "time_MJD", "flux_norm", "in_flare_now", "days_since_last_flare", "target_flare_45d", "target_flare_90d"]].copy()
    test_out["pred_prob_45d"] = test_p45
    test_out["pred_prob_90d"] = test_p90
    test_out["pred_prob_combined"] = test_p_comb
    test_out["pred_label_combined"] = pred_comb

    args.out_dir.mkdir(parents=True, exist_ok=True)
    metrics_df.to_csv(args.out_dir / "metrics_comparison.csv", index=False)
    test_out.to_csv(args.out_dir / "test_daily_predictions.csv", index=False, float_format="%.6g")

    if args.events_csv.exists():
        events_df = pd.read_csv(args.events_csv)
        ev_summary, ep_df = evaluate_event_level_early_warning(test_out, events_df, args.train_end_mjd, args.cooldown_days)
        pd.DataFrame([ev_summary]).to_csv(args.out_dir / "event_early_warning_summary.csv", index=False)
        ep_df.to_csv(args.out_dir / "test_episode_lead_times.csv", index=False)
    else:
        ev_summary = None

    w = meta_clf.coef_[0]
    print(f"\nMeta-stacker weights: w_45d={w[0]:.3f}, w_90d={w[1]:.3f}, w_(p45-p90)={w[2]:.3f}")
    print(f"Thresholds -> 45d: {thresh_45:.4f} | 90d: {thresh_90:.4f} | Combined: {thresh_comb:.4f}\n")
    print("=== Model & Regime Comparison (Held-Out Test Set) ===")
    print(metrics_df.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    print("\n=== Fresh Quiescent Onset Classification Report ===")
    print(classification_report(y_test_90[fresh_quiet_mask], pred_comb[fresh_quiet_mask], digits=4, zero_division=0))

    if ev_summary is not None:
        print("=== Event-Level Early-Warning Summary (Fresh Test Episodes) ===")
        for k, v in ev_summary.items():
            fmt_v = f"{v:.4f}" if isinstance(v, float) and np.isfinite(v) else str(v)
            print(f"  {k}: {fmt_v}")

    if args.plot_source:
        src_df = df[df["source"] == args.plot_source].copy().reset_index(drop=True)
        if not src_df.empty:
            p45_s = model_45.predict_proba(src_df[features])[:, 1]
            p90_s = model_90.predict_proba(src_df[features])[:, 1]
            pcomb_s = meta_clf.predict_proba(build_stacker_features(p45_s, p90_s))[:, 1]
            src_df["pred_prob_45d"] = p45_s
            src_df["pred_prob_90d"] = p90_s
            src_df["pred_prob_combined"] = pcomb_s
            src_df["pred_label_combined"] = apply_onset_alert_filter(
                src_df, pcomb_s, thresh_comb, args.min_consecutive_alerts, args.cooldown_days
            )
            plot_combined_forecast(
                src_df,
                thresh_combined=thresh_comb,
                thresh_45=thresh_45,
                min_consecutive=args.min_consecutive_alerts,
                cooldown_days=args.cooldown_days,
                train_end_mjd=args.train_end_mjd,
                out_path=args.out_dir / f"{args.plot_source}_combined_forecast.png",
            )


if __name__ == "__main__":
    plt.switch_backend("Agg")
    main()