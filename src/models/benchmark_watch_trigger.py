"""Cohort-adapted, calibrated XGBoost WATCH (90d) & TRIGGER (45d onset) forecaster.

Key design choices:
1. Bright-blazar cohort training (`--top-k-bright 20`, always including `--target-source`)
   selected strictly from pre-cutoff training data so noisy faint catalog sources do not
   dilute FSRQ precursor dynamics.
2. Includes all states (`in_flare_now == 0` and `1`) in training with `--target-source-weight`
   upweighting, while tuning the early-warning threshold (`T_quiet`) strictly on out-of-fold
   quiescent rows (`in_flare_now == 0`) so ongoing flares never inflate the threshold.
3. Shallow, strongly regularized XGBoost (`max_depth` 2–3, `reg_lambda=15.0`) + manual OOF
   Platt sigmoid probability calibration with regime-adaptive 180d/365d quantile ratios.
"""
import argparse
import time
from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    fbeta_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GroupKFold, GridSearchCV

if __package__:
    from .train_climatology import HISTORY_FEATURES
else:
    from train_climatology import HISTORY_FEATURES

try:
    from xgboost import XGBClassifier
except ImportError as exc:
    raise ImportError("xgboost is required. Install it with `pip install xgboost`.") from exc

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
    *HISTORY_FEATURES,
    "flare_duty_cycle_180d",
    "flare_duty_cycle_365d",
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


def mjd_to_datetime(mjd: pd.Series) -> pd.Series:
    return pd.to_datetime(mjd + 2400000.5, unit="D", origin="julian")


def select_bright_cohort(train_df: pd.DataFrame, target_source: str, top_k: int) -> list[str]:
    """Select top-K bright, active blazars using strictly pre-cutoff training statistics."""
    if top_k <= 0 or top_k >= train_df["source"].nunique():
        return sorted(train_df["source"].unique().tolist())

    stats = []
    for src, grp in train_df.groupby("source", sort=False):
        med_snr = float(grp["snr"].median()) if "snr" in grp.columns else 1.0
        flare_rate = float(grp["in_flare_now"].mean()) if "in_flare_now" in grp.columns else 0.0
        n_rows = len(grp)
        score = med_snr * np.sqrt(max(flare_rate, 0.01)) * np.log1p(n_rows)
        stats.append((src, score))

    stats.sort(key=lambda x: x[1], reverse=True)
    selected = [s for s, _ in stats[:top_k]]
    if target_source and target_source not in selected and target_source in set(train_df["source"]):
        selected[-1] = target_source
    return selected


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


def apply_persistence_filter(
    df: pd.DataFrame,
    probs: np.ndarray,
    threshold: float,
    min_consecutive: int,
    quiescent_only: bool = True,
) -> np.ndarray:
    """Trigger binary alert after `min_consecutive` causal detections >= threshold per source."""
    is_quiet = (
        (df["in_flare_now"].to_numpy(dtype=int) == 0)
        if (quiescent_only and "in_flare_now" in df.columns)
        else np.ones(len(df), dtype=bool)
    )
    raw = ((probs >= threshold) & is_quiet).astype(np.int8)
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


def block_permutation_pvalue(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    block_size: int = 30,
    n_perms: int = 1000,
    seed: int = 42,
) -> float:
    """Contiguous block permutation p-value for PR-AUC on autocorrelated light curves."""
    if len(np.unique(y_true)) < 2:
        return np.nan
    obs_ap = average_precision_score(y_true, y_prob)
    rng = np.random.default_rng(seed)
    n = len(y_true)
    blocks = [y_true[i:i + block_size] for i in range(0, n, block_size)]
    n_blocks = len(blocks)
    exceed = 0
    for _ in range(n_perms):
        perm_idx = rng.permutation(n_blocks)
        y_perm = np.concatenate([blocks[i] for i in perm_idx])[:n]
        if average_precision_score(y_perm, y_prob) >= obs_ap:
            exceed += 1
    return float((exceed + 1) / (n_perms + 1))


def compute_episode_lead_times(
    src_test_df: pd.DataFrame,
    events_df: pd.DataFrame,
    alert_col: str,
    horizon_days: float,
    train_end_mjd: float,
) -> list[dict]:
    """Measure pre-onset alert lead times (in days before episode start_MJD) for quiescent pre-windows."""
    src = str(src_test_df["source"].iloc[0])
    df = src_test_df.sort_values("time_MJD").reset_index(drop=True)
    t = df["time_MJD"].to_numpy(dtype=float)
    quiet = df["in_flare_now"].to_numpy(dtype=int) == 0
    alerts = (df[alert_col].to_numpy(dtype=int) == 1) & quiet

    ev = events_df[events_df["source"] == src].sort_values("start_MJD")
    results = []
    for _, row in ev[ev["start_MJD"] >= train_end_mjd].iterrows():
        s_mjd = float(row["start_MJD"])
        e_mjd = float(row["end_MJD"])
        if int(np.sum((t >= s_mjd) & (t <= e_mjd))) < 2:
            continue
        pre_mask = quiet & (t >= s_mjd - horizon_days) & (t < s_mjd)
        if int(pre_mask.sum()) == 0:
            continue
        pre_alert_times = t[pre_mask & alerts]
        lead = float(s_mjd - pre_alert_times[0]) if len(pre_alert_times) else np.nan
        results.append({
            "episode_start_MJD": s_mjd,
            "episode_end_MJD": e_mjd,
            "detected_pre_onset": len(pre_alert_times) > 0,
            "first_alert_lead_days": lead,
            "n_pre_alerts": int(len(pre_alert_times)),
        })
    return results


def eval_row(label: str, y_true: np.ndarray, y_prob: np.ndarray, y_pred: np.ndarray, beta: float) -> dict:
    has_both = len(np.unique(y_true)) > 1
    return {
        "evaluation_slice": label,
        "n_rows": int(len(y_true)),
        "pos_rate": float(y_true.mean()) if len(y_true) else np.nan,
        "roc_auc": float(roc_auc_score(y_true, y_prob)) if has_both else np.nan,
        "pr_auc": float(average_precision_score(y_true, y_prob)) if has_both else np.nan,
        "brier": float(brier_score_loss(y_true, y_prob)) if len(y_true) else np.nan,
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        f"f{beta:g}": float(fbeta_score(y_true, y_pred, beta=beta, zero_division=0)),
    }


def plot_xgboost_watch_trigger(
    src_df: pd.DataFrame,
    watch_thresh_quiet: float,
    trig_thresh_quiet: float,
    min_consecutive: int,
    train_end_mjd: float,
    out_path: Path,
) -> None:
    """Three-panel timeline: Normalized Flux + WATCH (90d) + TRIGGER (45d onset)."""
    src = str(src_df["source"].iloc[0])
    df = src_df.sort_values("time_MJD").copy()
    dates = mjd_to_datetime(df["time_MJD"])
    cutoff_dt = pd.to_datetime(train_end_mjd + 2400000.5, unit="D", origin="julian")
    purge_dt = pd.to_datetime((train_end_mjd - 90.0) + 2400000.5, unit="D", origin="julian")

    fig, (ax1, ax2, ax3) = plt.subplots(
        3, 1, figsize=(13.5, 9.2), sharex=True, gridspec_kw={"height_ratios": [1.25, 1.0, 1.0]}
    )

    # Panel 1: Light curve + true targets & active flare states
    ax1.errorbar(
        dates, df["flux_norm"], yerr=df.get("flux_error_norm"),
        fmt=".", ms=3.5, lw=0.6, alpha=0.65, color="#1f77b4", label="Normalized flux (F / F_q)"
    )
    ax1.axhline(1.0, color="grey", ls="--", lw=0.8, label="Quiescent baseline (1.0)")

    target_w = df["target_watch_90d"].to_numpy(dtype=int) == 1
    if target_w.any():
        ax1.scatter(dates[target_w], np.full(target_w.sum(), -0.45), color="#d62728", s=10, marker="o",
                    label="Flare in next 90d (WATCH target)")

    active = df["in_flare_now"].to_numpy(dtype=int) == 1
    if active.any():
        ax1.scatter(dates[active], np.full(active.sum(), -1.05), color="#9467bd", s=10, marker="s",
                    label="Active flare now (in_flare_now = 1)")

    ax1.set_ylabel("Flux / F_q")
    ax1.set_title(f"{src} — Cohort-Adapted Calibrated XGBoost WATCH (90d) vs. TRIGGER (45d Onset)")
    ax1.grid(True, alpha=0.25)

    # Panel 2: WATCH (90d)
    ax2.plot(dates, df["watch_prob"], color="#111111", lw=1.1, label="Calibrated XGBoost WATCH P(90d)")
    ax2.axhline(watch_thresh_quiet, color="#ff7f0e", ls="--", lw=1.0, label=f"Quiescent WATCH threshold ({watch_thresh_quiet:.2f})")
    for dt, flag in zip(dates, df["target_watch_90d"].to_numpy(dtype=int)):
        if flag == 1:
            ax2.axvspan(dt - pd.Timedelta(days=1.5), dt + pd.Timedelta(days=1.5), color="#d62728", alpha=0.14, lw=0)
    ax2.fill_between([], [], [], color="#d62728", alpha=0.25, label="True WATCH window (90d)")

    w_alerts = df["watch_alert_quiet"].to_numpy(dtype=int) == 1
    if w_alerts.any():
        ax2.scatter(dates[w_alerts], df.loc[w_alerts, "watch_prob"], color="#2ca02c", s=16, zorder=4,
                    label=f"Quiescent WATCH alert (>= {min_consecutive} bins)")
    ax2.set_ylim(-0.05, 1.05)
    ax2.set_ylabel("WATCH P(90d)")
    ax2.grid(True, alpha=0.25)

    # Panel 3: TRIGGER (45d New Onset)
    ax3.plot(dates, df["trigger_prob"], color="#1f77b4", lw=1.1, label="Calibrated XGBoost TRIGGER P(45d onset)")
    ax3.axhline(trig_thresh_quiet, color="#ff7f0e", ls="--", lw=1.0, label=f"Quiescent TRIGGER threshold ({trig_thresh_quiet:.2f})")
    for dt, flag in zip(dates, df["target_trigger_onset_45d"].to_numpy(dtype=int)):
        if flag == 1:
            ax3.axvspan(dt - pd.Timedelta(days=1.5), dt + pd.Timedelta(days=1.5), color="#9467bd", alpha=0.18, lw=0)
    ax3.fill_between([], [], [], color="#9467bd", alpha=0.25, label="True TRIGGER window (45d onset)")

    t_alerts = df["trigger_alert_quiet"].to_numpy(dtype=int) == 1
    if t_alerts.any():
        ax3.scatter(dates[t_alerts], df.loc[t_alerts, "trigger_prob"], color="#d62728", s=18, zorder=4,
                    label=f"Quiescent TRIGGER alert (>= {min_consecutive} bins)")
    ax3.set_ylim(-0.05, 1.05)
    ax3.set_ylabel("TRIGGER P(45d)")
    ax3.set_xlabel("Date")
    ax3.grid(True, alpha=0.25)

    for ax in (ax1, ax2, ax3):
        ax.axvspan(purge_dt, cutoff_dt, color="#888888", alpha=0.18, label="90d purge gap")
        ax.axvline(cutoff_dt, color="#000000", ls=":", lw=1.3, label="Test start (MJD 59910)")
        handles, labels = ax.get_legend_handles_labels()
        by_label = dict(zip(labels, handles))
        ax.legend(by_label.values(), by_label.keys(), loc="upper left", fontsize=7.8, frameon=True, ncol=2)

    ax3.xaxis.set_major_locator(mdates.YearLocator(1))
    ax3.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    plt.xticks(rotation=45)
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=250)
    plt.close(fig)
    print(f"Saved XGBoost WATCH vs. TRIGGER plot -> {out_path}")


def fit_calibrated_xgboost_task(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    quiet_train_mask: np.ndarray,
    groups_train: np.ndarray,
    sample_weights: np.ndarray,
    cv: GroupKFold,
    beta: float,
    task_label: str,
) -> tuple[tuple[XGBClassifier, LogisticRegression], float, float]:
    """Tune shallow regularized XGBoost, apply OOF Platt sigmoid calibration, and pick T_quiet."""
    t0 = time.perf_counter()
    print(f"[{task_label}] Tuning shallow regularized XGBoost on {len(X_train):,} cohort rows...", flush=True)

    base_clf = XGBClassifier(
        objective="binary:logistic",
        eval_metric="aucpr",
        tree_method="hist",
        n_estimators=220,
        subsample=0.8,
        colsample_bytree=0.75,
        reg_lambda=15.0,
        reg_alpha=2.0,
        random_state=42,
        n_jobs=1,
    )
    param_grid = {
        "max_depth": [2, 3],
        "learning_rate": [0.03, 0.06],
        "min_child_weight": [30, 60],
    }

    search = GridSearchCV(
        base_clf,
        param_grid=param_grid,
        scoring="average_precision",
        cv=cv,
        n_jobs=-1,
        refit=False,
    )
    search.fit(X_train, y_train, groups=groups_train, sample_weight=sample_weights)
    best_params = search.best_params_

    # Compute out-of-fold raw probabilities cleanly across GroupKFold splits
    oof_raw = np.zeros(len(X_train), dtype=np.float64)
    for tr_idx, va_idx in cv.split(X_train, y_train, groups_train):
        fold_clf = XGBClassifier(
            objective="binary:logistic",
            eval_metric="aucpr",
            tree_method="hist",
            n_estimators=220,
            subsample=0.8,
            colsample_bytree=0.75,
            reg_lambda=15.0,
            reg_alpha=2.0,
            random_state=42,
            n_jobs=-1,
            **best_params,
        )
        fold_clf.fit(
            X_train.iloc[tr_idx],
            y_train[tr_idx],
            sample_weight=sample_weights[tr_idx],
        )
        oof_raw[va_idx] = fold_clf.predict_proba(X_train.iloc[va_idx])[:, 1]

    # Fit Platt sigmoid calibrator on OOF log-odds (weighted by sample_weights)
    eps = 1e-6
    clipped = np.clip(oof_raw, eps, 1.0 - eps)
    oof_logits = np.log(clipped / (1.0 - clipped)).reshape(-1, 1)
    calibrator = LogisticRegression(solver="lbfgs")
    calibrator.fit(oof_logits, y_train, sample_weight=sample_weights)
    oof_probs = calibrator.predict_proba(oof_logits)[:, 1]

    # Tune threshold strictly on quiescent OOF probabilities
    thresh_quiet = find_optimal_threshold(y_train[quiet_train_mask], oof_probs[quiet_train_mask], beta=beta)
    quiet_oof_ap = float(average_precision_score(y_train[quiet_train_mask], oof_probs[quiet_train_mask]))

    # Refit final XGBoost model on 100% of cohort training rows
    final_xgb = XGBClassifier(
        objective="binary:logistic",
        eval_metric="aucpr",
        tree_method="hist",
        n_estimators=220,
        subsample=0.8,
        colsample_bytree=0.75,
        reg_lambda=15.0,
        reg_alpha=2.0,
        random_state=42,
        n_jobs=-1,
        **best_params,
    )
    final_xgb.fit(X_train, y_train, sample_weight=sample_weights)

    elapsed = time.perf_counter() - t0
    print(
        f"  -> Done in {elapsed:.1f}s | Best params={best_params} | "
        f"Quiet OOF PR-AUC={quiet_oof_ap:.4f} | Thresh_quiet(F_{beta:g})={thresh_quiet:.4f}",
        flush=True,
    )
    return (final_xgb, calibrator), thresh_quiet, quiet_oof_ap


def predict_calibrated(model_pair: tuple[XGBClassifier, LogisticRegression], X: pd.DataFrame) -> np.ndarray:
    xgb_model, calibrator = model_pair
    eps = 1e-6
    raw = xgb_model.predict_proba(X)[:, 1]
    clipped = np.clip(raw, eps, 1.0 - eps)
    logits = np.log(clipped / (1.0 - clipped)).reshape(-1, 1)
    return calibrator.predict_proba(logits)[:, 1]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", type=Path, default=Path("cleaned/forecast_90d_dataset.csv"))
    ap.add_argument("--events-csv", type=Path, default=Path("cleaned/flares/events_bayesian-blocks.csv"))
    ap.add_argument("--out-dir", type=Path, default=Path("results/xgboost_cohort_calibrated"))
    ap.add_argument("--target-source", type=str, default="4FGL_J1048.4+7143")
    ap.add_argument("--top-k-bright", type=int, default=20,
                    help="Number of bright active blazars in training cohort (0 = use all sources; default: 20)")
    ap.add_argument("--target-source-weight", type=float, default=4.0,
                    help="Sample weight multiplier for target-source pre-cutoff training rows (default: 4.0)")
    ap.add_argument("--train-end-mjd", type=float, default=59910.0)
    ap.add_argument("--beta", type=float, default=0.75, help="F_beta weight on quiescent OOF probabilities")
    ap.add_argument("--min-consecutive-alerts", type=int, default=2)
    ap.add_argument("--n-perms", type=int, default=1000)
    ap.add_argument("--cv-folds", type=int, default=4)
    args = ap.parse_args()

    df = pd.read_csv(args.dataset).replace([np.inf, -np.inf], np.nan)
    if "flux_ratio_to_q70_365d" not in df.columns:
        raise ValueError("Run `python src/build_forecast_dataset.py` first to generate regime-adaptive 365d features.")

    features = [c for c in FEATURE_COLS if c in df.columns]
    events_df = pd.read_csv(args.events_csv) if args.events_csv.exists() else pd.DataFrame()

    train_full = df[df["split"] == "train"].copy()
    cohort_sources = select_bright_cohort(train_full, args.target_source, args.top_k_bright)
    train_df = train_full[train_full["source"].isin(cohort_sources)].copy().reset_index(drop=True)
    test_df = df[df["split"] == "test"].copy().reset_index(drop=True)

    print(f"Selected bright-blazar training cohort ({len(cohort_sources)} sources, {len(train_df):,} train rows).")

    X_train = train_df[features].astype(np.float32)
    groups_train = train_df["source"].to_numpy()
    quiet_train_mask = train_df["in_flare_now"].to_numpy(dtype=int) == 0
    sample_weights = np.where(
        train_df["source"].to_numpy() == args.target_source, args.target_source_weight, 1.0
    ).astype(np.float32)

    X_test = test_df[features].astype(np.float32)
    n_splits = min(args.cv_folds, train_df["source"].nunique())
    cv = GroupKFold(n_splits=n_splits)

    # 1. Fit Calibrated XGBoost WATCH (90d) on all cohort rows, threshold tuned on quiescent OOF
    y_train_watch = train_df["target_watch_90d"].to_numpy(dtype=int)
    model_watch, thresh_watch_q, _ = fit_calibrated_xgboost_task(
        X_train, y_train_watch, quiet_train_mask, groups_train, sample_weights, cv, beta=args.beta, task_label="WATCH_90D"
    )

    # 2. Fit Calibrated XGBoost TRIGGER (45d onset) on all cohort rows, threshold tuned on quiescent OOF
    y_train_trig = train_df["target_trigger_onset_45d"].to_numpy(dtype=int)
    model_trig, thresh_trig_q, _ = fit_calibrated_xgboost_task(
        X_train, y_train_trig, quiet_train_mask, groups_train, sample_weights, cv, beta=args.beta, task_label="TRIGGER_45D_ONSET"
    )

    # 3. Evaluate on held-out test set (separated into COHORT QUIESCENT vs ALL CATALOG QUIESCENT)
    watch_probs = predict_calibrated(model_watch, X_test)
    watch_alerts_q = apply_persistence_filter(test_df, watch_probs, thresh_watch_q, args.min_consecutive_alerts, quiescent_only=True)

    trig_probs = predict_calibrated(model_trig, X_test)
    trig_alerts_q = apply_persistence_filter(test_df, trig_probs, thresh_trig_q, args.min_consecutive_alerts, quiescent_only=True)

    y_test_watch = test_df["target_watch_90d"].to_numpy(dtype=int)
    y_test_trig = test_df["target_trigger_onset_45d"].to_numpy(dtype=int)
    quiet_mask = test_df["in_flare_now"].to_numpy(dtype=int) == 0
    cohort_test_quiet = quiet_mask & test_df["source"].isin(cohort_sources).to_numpy()

    summary_df = pd.DataFrame([
        eval_row("WATCH_90D | cohort_test_quiescent", y_test_watch[cohort_test_quiet], watch_probs[cohort_test_quiet], watch_alerts_q[cohort_test_quiet], args.beta),
        eval_row("WATCH_90D | all_catalog_test_quiescent", y_test_watch[quiet_mask], watch_probs[quiet_mask], watch_alerts_q[quiet_mask], args.beta),
        eval_row("TRIGGER_45D | cohort_test_quiescent", y_test_trig[cohort_test_quiet], trig_probs[cohort_test_quiet], trig_alerts_q[cohort_test_quiet], args.beta),
        eval_row("TRIGGER_45D | all_catalog_test_quiescent", y_test_trig[quiet_mask], trig_probs[quiet_mask], trig_alerts_q[quiet_mask], args.beta),
    ])

    args.out_dir.mkdir(parents=True, exist_ok=True)
    summary_df.to_csv(args.out_dir / "metrics_summary.csv", index=False)

    print("\n=== Cohort-Adapted Calibrated XGBoost: Held-Out Quiescent Verification ===")
    print(summary_df.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    # 4. Target-source specific metrics, block-permutation p_perm, lead times, and plot
    src_test_mask = test_df["source"].to_numpy() == args.target_source
    src_quiet_test_mask = src_test_mask & quiet_mask
    if src_quiet_test_mask.any():
        p_perm_w = block_permutation_pvalue(y_test_watch[src_quiet_test_mask], watch_probs[src_quiet_test_mask], n_perms=args.n_perms)
        p_perm_t = block_permutation_pvalue(y_test_trig[src_quiet_test_mask], trig_probs[src_quiet_test_mask], n_perms=args.n_perms)
        print(f"\n=== Target Source: {args.target_source} (Quiescent Test Regime) ===")
        print(
            f"  WATCH (90d):   ROC-AUC={roc_auc_score(y_test_watch[src_quiet_test_mask], watch_probs[src_quiet_test_mask]):.4f} | "
            f"PR-AUC={average_precision_score(y_test_watch[src_quiet_test_mask], watch_probs[src_quiet_test_mask]):.4f} | "
            f"p_perm={p_perm_w:.4f}"
        )
        if len(np.unique(y_test_trig[src_quiet_test_mask])) > 1:
            print(
                f"  TRIGGER (45d): ROC-AUC={roc_auc_score(y_test_trig[src_quiet_test_mask], trig_probs[src_quiet_test_mask]):.4f} | "
                f"PR-AUC={average_precision_score(y_test_trig[src_quiet_test_mask], trig_probs[src_quiet_test_mask]):.4f} | "
                f"p_perm={p_perm_t:.4f}"
            )

        if not events_df.empty:
            tmp_src = test_df[src_test_mask].copy()
            tmp_src["watch_alert_q"] = watch_alerts_q[src_test_mask]
            tmp_src["trigger_alert_q"] = trig_alerts_q[src_test_mask]
            w_leads = compute_episode_lead_times(tmp_src, events_df, "watch_alert_q", 90.0, args.train_end_mjd)
            t_leads = compute_episode_lead_times(tmp_src, events_df, "trigger_alert_q", 45.0, args.train_end_mjd)
            print(f"  WATCH pre-onset episode leads (with pre-obs):   {w_leads}")
            print(f"  TRIGGER pre-onset episode leads (with pre-obs): {t_leads}")

    src_full = df[df["source"] == args.target_source].copy().reset_index(drop=True)
    if not src_full.empty:
        src_X = src_full[features].astype(np.float32)
        src_full["watch_prob"] = predict_calibrated(model_watch, src_X)
        src_full["watch_alert_quiet"] = apply_persistence_filter(
            src_full, src_full["watch_prob"].to_numpy(), thresh_watch_q, args.min_consecutive_alerts, quiescent_only=True
        )
        src_full["trigger_prob"] = predict_calibrated(model_trig, src_X)
        src_full["trigger_alert_quiet"] = apply_persistence_filter(
            src_full, src_full["trigger_prob"].to_numpy(), thresh_trig_q, args.min_consecutive_alerts, quiescent_only=True
        )
        plot_xgboost_watch_trigger(
            src_full,
            watch_thresh_quiet=thresh_watch_q,
            trig_thresh_quiet=thresh_trig_q,
            min_consecutive=args.min_consecutive_alerts,
            train_end_mjd=args.train_end_mjd,
            out_path=args.out_dir / f"{args.target_source}_xgboost_watch_trigger.png",
        )


if __name__ == "__main__":
    plt.switch_backend("Agg")
    main()