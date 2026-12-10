"""Standalone multi-model & low-activity regime comparison for WATCH (90d) & TRIGGER (45d).

Save as `src/models/compare_models_and_regimes.py` so existing `benchmark_watch_trigger.py`
code and `results/xgboost_cohort_calibrated/` artifacts remain untouched.

Outputs (written to `results/multimodel_regime_benchmark/`):
1. `multi_model_comparison.csv` — Calibrated XGBoost vs. HistGradientBoosting, ExtraTrees,
   and L2 Logistic Regression on the Bright Cohort & `4FGL_J1048.4+7143`.
2. `low_activity_regime_comparison.csv` — Zero-shot transfer performance across
   Moderate-Activity and Low-Activity blazars excluded from the bright training cohort.
3. `4FGL_J1048.4+7143_all_models_overlay.png` — Direct overlay of WATCH & TRIGGER
   probability curves across all 4 models on the target blazar.
4. `<less_active_source>_low_activity_forecast.png` — 3-panel early-warning forecast on a
   held-out low/moderate-activity blazar.
"""
import argparse
import time
from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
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
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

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


def assign_activity_regimes(df: pd.DataFrame, cohort_sources: list[str]) -> dict[str, np.ndarray]:
    """Partition sources into Bright Cohort, Moderate-Activity, and Low-Activity regimes."""
    train_df = df[df["split"] == "train"]
    duty_by_src = train_df.groupby("source")["in_flare_now"].mean().to_dict()
    cohort_set = set(cohort_sources)

    src_arr = df["source"].to_numpy()
    duty_arr = np.array([duty_by_src.get(s, 0.0) for s in src_arr], dtype=float)
    in_cohort = np.isin(src_arr, list(cohort_set))

    non_cohort_duties = [d for s, d in duty_by_src.items() if s not in cohort_set and d > 0]
    med_duty = float(np.median(non_cohort_duties)) if non_cohort_duties else 0.05

    return {
        "1_Bright_Cohort": in_cohort,
        "2_Moderate_Activity": (~in_cohort) & (duty_arr >= med_duty),
        "3_Low_Activity": (~in_cohort) & (duty_arr > 0.0) & (duty_arr < med_duty),
        "4_All_Catalog": np.ones(len(df), dtype=bool),
    }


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
    n_perms: int = 500,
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


def build_model_specs() -> dict[str, tuple[object, dict, str]]:
    """Return candidate model factories, hyperparameter grids, and sample_weight param names."""
    return {
        "xgboost": (
            XGBClassifier(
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
            ),
            {"max_depth": [2, 3], "learning_rate": [0.03, 0.06], "min_child_weight": [30, 60]},
            "sample_weight",
        ),
        "histgb": (
            HistGradientBoostingClassifier(
                loss="log_loss",
                max_iter=220,
                l2_regularization=15.0,
                early_stopping=False,
                random_state=42,
            ),
            {"max_leaf_nodes": [7, 15], "learning_rate": [0.03, 0.06], "min_samples_leaf": [40, 80]},
            "sample_weight",
        ),
        "extra_trees": (
            Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("clf", ExtraTreesClassifier(
                    n_estimators=200,
                    max_features="sqrt",
                    random_state=42,
                    n_jobs=1,
                )),
            ]),
            {"clf__max_depth": [6, 10], "clf__min_samples_leaf": [25, 50]},
            "clf__sample_weight",
        ),
        "linear_lr": (
            Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(solver="lbfgs", max_iter=500, tol=1e-3, random_state=42)),
            ]),
            {"clf__C": [0.01, 0.1, 1.0]},
            "clf__sample_weight",
        ),
    }


def clone_with_params(base_estimator: object, best_params: dict, use_all_cores: bool = True) -> object:
    est = clone(base_estimator)
    est.set_params(**best_params)
    if use_all_cores:
        params = est.get_params()
        if "n_jobs" in params:
            est.set_params(n_jobs=-1)
        if "clf__n_jobs" in params:
            est.set_params(clf__n_jobs=-1)
    return est


def fit_calibrated_candidate(
    model_name: str,
    base_estimator: object,
    param_grid: dict,
    weight_param: str,
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    quiet_train_mask: np.ndarray,
    groups_train: np.ndarray,
    sample_weights: np.ndarray,
    cv: GroupKFold,
    beta: float,
    task_label: str,
) -> tuple[tuple[object, LogisticRegression], float, float]:
    """Tune candidate model, apply OOF Platt sigmoid calibration, and select T_quiet."""
    t0 = time.perf_counter()
    print(f"[{task_label} | {model_name}] Tuning on {len(X_train):,} cohort rows...", flush=True)

    search = GridSearchCV(
        base_estimator,
        param_grid=param_grid,
        scoring="average_precision",
        cv=cv,
        n_jobs=-1,
        refit=False,
    )
    search.fit(X_train, y_train, groups=groups_train, **{weight_param: sample_weights})
    best_params = search.best_params_

    oof_raw = np.zeros(len(X_train), dtype=np.float64)
    for tr_idx, va_idx in cv.split(X_train, y_train, groups_train):
        fold_est = clone_with_params(base_estimator, best_params, use_all_cores=True)
        fold_est.fit(X_train.iloc[tr_idx], y_train[tr_idx], **{weight_param: sample_weights[tr_idx]})
        oof_raw[va_idx] = fold_est.predict_proba(X_train.iloc[va_idx])[:, 1]

    eps = 1e-6
    clipped = np.clip(oof_raw, eps, 1.0 - eps)
    oof_logits = np.log(clipped / (1.0 - clipped)).reshape(-1, 1)
    calibrator = LogisticRegression(solver="lbfgs")
    calibrator.fit(oof_logits, y_train, sample_weight=sample_weights)
    oof_probs = calibrator.predict_proba(oof_logits)[:, 1]

    thresh_quiet = find_optimal_threshold(y_train[quiet_train_mask], oof_probs[quiet_train_mask], beta=beta)
    quiet_oof_ap = float(average_precision_score(y_train[quiet_train_mask], oof_probs[quiet_train_mask]))

    final_est = clone_with_params(base_estimator, best_params, use_all_cores=True)
    final_est.fit(X_train, y_train, **{weight_param: sample_weights})

    elapsed = time.perf_counter() - t0
    print(
        f"  -> {model_name} finished in {elapsed:.1f}s | Quiet OOF PR-AUC={quiet_oof_ap:.4f} | "
        f"Thresh_quiet(F_{beta:g})={thresh_quiet:.4f}",
        flush=True,
    )
    return (final_est, calibrator), thresh_quiet, quiet_oof_ap


def predict_calibrated(model_pair: tuple[object, LogisticRegression], X: pd.DataFrame) -> np.ndarray:
    est, calibrator = model_pair
    eps = 1e-6
    raw = est.predict_proba(X)[:, 1]
    clipped = np.clip(raw, eps, 1.0 - eps)
    logits = np.log(clipped / (1.0 - clipped)).reshape(-1, 1)
    return calibrator.predict_proba(logits)[:, 1]


def plot_multimodel_overlay(
    src_df: pd.DataFrame,
    watch_probs_by_model: dict[str, np.ndarray],
    trig_probs_by_model: dict[str, np.ndarray],
    train_end_mjd: float,
    out_path: Path,
) -> None:
    """Three-panel direct overlay comparing all candidate models on the target blazar."""
    src = str(src_df["source"].iloc[0])
    order = np.argsort(src_df["time_MJD"].to_numpy())
    df = src_df.iloc[order].reset_index(drop=True)
    dates = mjd_to_datetime(df["time_MJD"])
    cutoff_dt = pd.to_datetime(train_end_mjd + 2400000.5, unit="D", origin="julian")
    purge_dt = pd.to_datetime((train_end_mjd - 90.0) + 2400000.5, unit="D", origin="julian")

    palette = {
        "xgboost": "#111111",
        "histgb": "#1f77b4",
        "extra_trees": "#2ca02c",
        "linear_lr": "#d62728",
    }

    fig, (ax1, ax2, ax3) = plt.subplots(
        3, 1, figsize=(13.5, 9.2), sharex=True, gridspec_kw={"height_ratios": [1.2, 1.0, 1.0]}
    )

    ax1.errorbar(
        dates, df["flux_norm"], yerr=df.get("flux_error_norm"),
        fmt=".", ms=3.5, lw=0.6, alpha=0.65, color="#1f77b4", label="Normalized flux (F / F_q)"
    )
    ax1.axhline(1.0, color="grey", ls="--", lw=0.8, label="Quiescent baseline (1.0)")
    active = df["in_flare_now"].to_numpy(dtype=int) == 1
    if active.any():
        ax1.scatter(dates[active], np.full(active.sum(), -0.75), color="#9467bd", s=10, marker="s",
                    label="Active flare now (in_flare_now = 1)")
    ax1.set_ylabel("Flux / F_q")
    ax1.set_title(f"{src} — Side-by-Side Model Comparison: WATCH (90d) & TRIGGER (45d Onset)")
    ax1.grid(True, alpha=0.25)

    for dt, flag in zip(dates, df["target_watch_90d"].to_numpy(dtype=int)):
        if flag == 1:
            ax2.axvspan(dt - pd.Timedelta(days=1.5), dt + pd.Timedelta(days=1.5), color="#d62728", alpha=0.12, lw=0)
    ax2.fill_between([], [], [], color="#d62728", alpha=0.22, label="True WATCH window (90d)")
    for m_name, p_arr in watch_probs_by_model.items():
        ax2.plot(dates, p_arr[order], lw=1.15, alpha=0.9, color=palette.get(m_name), label=f"WATCH [{m_name}]")
    ax2.set_ylim(-0.05, 1.05)
    ax2.set_ylabel("WATCH P(90d)")
    ax2.grid(True, alpha=0.25)

    for dt, flag in zip(dates, df["target_trigger_onset_45d"].to_numpy(dtype=int)):
        if flag == 1:
            ax3.axvspan(dt - pd.Timedelta(days=1.5), dt + pd.Timedelta(days=1.5), color="#9467bd", alpha=0.16, lw=0)
    ax3.fill_between([], [], [], color="#9467bd", alpha=0.25, label="True TRIGGER window (45d onset)")
    for m_name, p_arr in trig_probs_by_model.items():
        ax3.plot(dates, p_arr[order], lw=1.15, alpha=0.9, color=palette.get(m_name), label=f"TRIGGER [{m_name}]")
    ax3.set_ylim(-0.05, 1.05)
    ax3.set_ylabel("TRIGGER P(45d)")
    ax3.set_xlabel("Date")
    ax3.grid(True, alpha=0.25)

    for ax in (ax1, ax2, ax3):
        ax.axvspan(purge_dt, cutoff_dt, color="#888888", alpha=0.18, label="90d purge gap")
        ax.axvline(cutoff_dt, color="#000000", ls=":", lw=1.3, label="Test start (MJD 59910)")
        handles, labels = ax.get_legend_handles_labels()
        by_label = dict(zip(labels, handles))
        ax.legend(by_label.values(), by_label.keys(), loc="upper left", fontsize=7.8, frameon=True, ncol=3)

    ax3.xaxis.set_major_locator(mdates.YearLocator(1))
    ax3.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    plt.xticks(rotation=45)
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=250)
    plt.close(fig)
    print(f"Saved multi-model overlay plot -> {out_path}")


def plot_single_source_forecast(
    src_df: pd.DataFrame,
    best_watch_name: str,
    watch_thresh_quiet: float,
    best_trig_name: str,
    trig_thresh_quiet: float,
    min_consecutive: int,
    train_end_mjd: float,
    subtitle_tag: str,
    out_path: Path,
) -> None:
    """Three-panel forecast plot for an out-of-cohort less-active blazar."""
    src = str(src_df["source"].iloc[0])
    df = src_df.sort_values("time_MJD").copy()
    dates = mjd_to_datetime(df["time_MJD"])
    cutoff_dt = pd.to_datetime(train_end_mjd + 2400000.5, unit="D", origin="julian")
    purge_dt = pd.to_datetime((train_end_mjd - 90.0) + 2400000.5, unit="D", origin="julian")

    fig, (ax1, ax2, ax3) = plt.subplots(
        3, 1, figsize=(13.5, 9.2), sharex=True, gridspec_kw={"height_ratios": [1.25, 1.0, 1.0]}
    )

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
    ax1.set_title(f"{src} ({subtitle_tag}) — WATCH [{best_watch_name}] vs. TRIGGER [{best_trig_name}]")
    ax1.grid(True, alpha=0.25)

    ax2.plot(dates, df["watch_prob"], color="#111111", lw=1.1, label=f"WATCH P(90d) [{best_watch_name}]")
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

    ax3.plot(dates, df["trigger_prob"], color="#1f77b4", lw=1.1, label=f"TRIGGER P(45d onset) [{best_trig_name}]")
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
    print(f"Saved less-active source forecast plot -> {out_path}")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", type=Path, default=Path("cleaned/forecast_90d_dataset.csv"))
    ap.add_argument("--events-csv", type=Path, default=Path("cleaned/flares/events_bayesian-blocks.csv"))
    ap.add_argument("--out-dir", type=Path, default=Path("results/multimodel_regime_benchmark"))
    ap.add_argument("--target-source", type=str, default="4FGL_J1048.4+7143")
    ap.add_argument("--top-k-bright", type=int, default=20)
    ap.add_argument("--target-source-weight", type=float, default=4.0)
    ap.add_argument("--train-end-mjd", type=float, default=59910.0)
    ap.add_argument("--beta", type=float, default=0.75)
    ap.add_argument("--min-consecutive-alerts", type=int, default=2)
    ap.add_argument("--n-perms", type=int, default=500)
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

    print(f"Bright-blazar training cohort: {len(cohort_sources)} sources ({len(train_df):,} train rows).")

    X_train = train_df[features].astype(np.float32)
    groups_train = train_df["source"].to_numpy()
    quiet_train_mask = train_df["in_flare_now"].to_numpy(dtype=int) == 0
    sample_weights = np.where(
        train_df["source"].to_numpy() == args.target_source, args.target_source_weight, 1.0
    ).astype(np.float32)

    X_test = test_df[features].astype(np.float32)
    quiet_test_mask = test_df["in_flare_now"].to_numpy(dtype=int) == 0
    regime_masks = assign_activity_regimes(df, cohort_sources)
    test_regime_masks = {k: v[df["split"].to_numpy() == "test"] & quiet_test_mask for k, v in regime_masks.items()}

    n_splits = min(args.cv_folds, train_df["source"].nunique())
    cv = GroupKFold(n_splits=n_splits)
    model_specs = build_model_specs()

    model_bench_rows = []
    regime_rows = []
    artifacts = {"watch": {}, "trigger": {}}

    tasks = [
        ("watch", "target_watch_90d", 90.0),
        ("trigger", "target_trigger_onset_45d", 45.0),
    ]

    for task_name, target_col, horizon_days in tasks:
        y_train = train_df[target_col].to_numpy(dtype=int)
        y_test = test_df[target_col].to_numpy(dtype=int)

        for model_name, (base_est, grid, w_param) in model_specs.items():
            cal_pair, thresh_q, quiet_oof_ap = fit_calibrated_candidate(
                model_name, base_est, grid, w_param, X_train, y_train, quiet_train_mask,
                groups_train, sample_weights, cv, args.beta, task_name.upper()
            )
            probs = predict_calibrated(cal_pair, X_test)
            alerts = apply_persistence_filter(test_df, probs, thresh_q, args.min_consecutive_alerts, quiescent_only=True)

            src_q_mask = (test_df["source"].to_numpy() == args.target_source) & quiet_test_mask
            src_roc = float(roc_auc_score(y_test[src_q_mask], probs[src_q_mask])) if len(np.unique(y_test[src_q_mask])) > 1 else np.nan
            src_pr = float(average_precision_score(y_test[src_q_mask], probs[src_q_mask])) if len(np.unique(y_test[src_q_mask])) > 1 else np.nan
            p_perm = block_permutation_pvalue(y_test[src_q_mask], probs[src_q_mask], n_perms=args.n_perms) if src_q_mask.any() else np.nan

            ep_str, lead_str = "n/a", "n/a"
            if not events_df.empty and src_q_mask.any():
                tmp_src = test_df[test_df["source"] == args.target_source].copy()
                tmp_src["alert_tmp"] = alerts[test_df["source"].to_numpy() == args.target_source]
                leads = compute_episode_lead_times(tmp_src, events_df, "alert_tmp", horizon_days, args.train_end_mjd)
                if leads:
                    caught = sum(e["detected_pre_onset"] for e in leads)
                    ep_str = f"{caught}/{len(leads)}"
                    lead_vals = [f"{e['first_alert_lead_days']:.1f}d" for e in leads if e["detected_pre_onset"]]
                    lead_str = ", ".join(lead_vals) if lead_vals else "none"

            cohort_q = test_regime_masks["1_Bright_Cohort"]
            model_bench_rows.append({
                "task": task_name.upper(),
                "model": model_name,
                "quiet_oof_pr_auc": quiet_oof_ap,
                "thresh_quiet": thresh_q,
                "cohort_quiet_roc_auc": float(roc_auc_score(y_test[cohort_q], probs[cohort_q])),
                "cohort_quiet_pr_auc": float(average_precision_score(y_test[cohort_q], probs[cohort_q])),
                "cohort_quiet_prec": float(precision_score(y_test[cohort_q], alerts[cohort_q], zero_division=0)),
                "cohort_quiet_rec": float(recall_score(y_test[cohort_q], alerts[cohort_q], zero_division=0)),
                "src_quiet_roc_auc": src_roc,
                "src_quiet_pr_auc": src_pr,
                "src_p_perm": p_perm,
                "src_episodes": ep_str,
                "src_leads": lead_str,
            })

            for regime_name, r_mask in test_regime_masks.items():
                if not r_mask.any() or len(np.unique(y_test[r_mask])) < 2:
                    continue
                regime_rows.append({
                    "task": task_name.upper(),
                    "model": model_name,
                    "activity_regime": regime_name,
                    "n_quiescent_rows": int(r_mask.sum()),
                    "pos_rate": float(y_test[r_mask].mean()),
                    "roc_auc": float(roc_auc_score(y_test[r_mask], probs[r_mask])),
                    "pr_auc": float(average_precision_score(y_test[r_mask], probs[r_mask])),
                    "brier": float(brier_score_loss(y_test[r_mask], probs[r_mask])),
                    "precision": float(precision_score(y_test[r_mask], alerts[r_mask], zero_division=0)),
                    "recall": float(recall_score(y_test[r_mask], alerts[r_mask], zero_division=0)),
                    f"f{args.beta:g}": float(fbeta_score(y_test[r_mask], alerts[r_mask], beta=args.beta, zero_division=0)),
                })

            artifacts[task_name][model_name] = {
                "pair": cal_pair,
                "thresh_q": thresh_q,
                "oof_ap": quiet_oof_ap,
            }

    args.out_dir.mkdir(parents=True, exist_ok=True)
    bench_df = pd.DataFrame(model_bench_rows)
    regime_df = pd.DataFrame(regime_rows)
    bench_df.to_csv(args.out_dir / "multi_model_comparison.csv", index=False)
    regime_df.to_csv(args.out_dir / "low_activity_regime_comparison.csv", index=False)

    print("\n=== 1. Multi-Model Comparison (Cohort & Target Source Quiescent Verification) ===")
    print(bench_df.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    print("\n=== 2. Generalization Across Blazar Activity Regimes (Quiescent Test States) ===")
    print(regime_df.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    # Plot A: All 4 models overlaid on 4FGL_J1048.4+7143
    src_target_df = df[df["source"] == args.target_source].copy().reset_index(drop=True)
    if not src_target_df.empty:
        src_X = src_target_df[features].astype(np.float32)
        w_overlay = {m: predict_calibrated(art["pair"], src_X) for m, art in artifacts["watch"].items()}
        t_overlay = {m: predict_calibrated(art["pair"], src_X) for m, art in artifacts["trigger"].items()}
        plot_multimodel_overlay(
            src_target_df,
            watch_probs_by_model=w_overlay,
            trig_probs_by_model=t_overlay,
            train_end_mjd=args.train_end_mjd,
            out_path=args.out_dir / f"{args.target_source}_all_models_overlay.png",
        )

    # Plot B: Representative Low/Moderate-Activity out-of-cohort blazar
    best_w_name = max(artifacts["watch"].items(), key=lambda kv: kv[1]["oof_ap"])[0]
    best_t_name = max(artifacts["trigger"].items(), key=lambda kv: kv[1]["oof_ap"])[0]
    w_art = artifacts["watch"][best_w_name]
    t_art = artifacts["trigger"][best_t_name]

    low_mod_mask = test_regime_masks["2_Moderate_Activity"] | test_regime_masks["3_Low_Activity"]
    candidate_low_sources = test_df.loc[low_mod_mask & (test_df["target_trigger_onset_45d"] == 1), "source"].value_counts()
    if not candidate_low_sources.empty:
        less_active_src = str(candidate_low_sources.index[0])
        low_df = df[df["source"] == less_active_src].copy().reset_index(drop=True)
        low_X = low_df[features].astype(np.float32)
        low_df["watch_prob"] = predict_calibrated(w_art["pair"], low_X)
        low_df["watch_alert_quiet"] = apply_persistence_filter(
            low_df, low_df["watch_prob"].to_numpy(), w_art["thresh_q"], args.min_consecutive_alerts, quiescent_only=True
        )
        low_df["trigger_prob"] = predict_calibrated(t_art["pair"], low_X)
        low_df["trigger_alert_quiet"] = apply_persistence_filter(
            low_df, low_df["trigger_prob"].to_numpy(), t_art["thresh_q"], args.min_consecutive_alerts, quiescent_only=True
        )
        plot_single_source_forecast(
            low_df,
            best_watch_name=best_w_name,
            watch_thresh_quiet=w_art["thresh_q"],
            best_trig_name=best_t_name,
            trig_thresh_quiet=t_art["thresh_q"],
            min_consecutive=args.min_consecutive_alerts,
            train_end_mjd=args.train_end_mjd,
            subtitle_tag="Less-Active Out-of-Cohort Source",
            out_path=args.out_dir / f"{less_active_src}_low_activity_forecast.png",
        )


if __name__ == "__main__":
    plt.switch_backend("Agg")
    main()