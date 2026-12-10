"""Train, evaluate, and plot a leak-free Logistic Regression model for 90-day flare forecasting."""
import argparse
from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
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
from sklearn.model_selection import GroupKFold, GridSearchCV

if __package__:
    from .train_climatology import HISTORY_FEATURES
else:
    from train_climatology import HISTORY_FEATURES
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

# Scale-invariant, causal features (excludes raw flux, ts, snr, photon_index, and in_flare_now)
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
TARGET_COL = "target_flare_90d"


def mjd_to_datetime(mjd: pd.Series) -> pd.Series:
    return pd.to_datetime(mjd + 2400000.5, unit="D", origin="julian")


def find_optimal_threshold(y_true: np.ndarray, y_prob: np.ndarray, beta: float = 0.5) -> float:
    """Select probability threshold that maximizes F_beta on training probabilities."""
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


def apply_persistence_filter(df: pd.DataFrame, probs: np.ndarray, threshold: float, min_consecutive: int) -> np.ndarray:
    """Trigger binary alert only after `min_consecutive` causal detections >= threshold per source."""
    raw = (probs >= threshold).astype(np.int8)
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
    """Compute threshold-free and thresholded classification metrics."""
    has_both = len(np.unique(y_true)) > 1
    return {
        "subset": name,
        "n_rows": int(len(y_true)),
        "positive_rate": float(y_true.mean()),
        "roc_auc": float(roc_auc_score(y_true, y_prob)) if has_both else np.nan,
        "pr_auc": float(average_precision_score(y_true, y_prob)) if has_both else np.nan,
        "brier_score": float(brier_score_loss(y_true, y_prob)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        f"f{beta:g}_score": float(fbeta_score(y_true, y_pred, beta=beta, zero_division=0)),
    }


def plot_source_forecast(
    source_df: pd.DataFrame,
    threshold: float,
    min_consecutive: int,
    train_end_mjd: float,
    out_path: Path,
) -> None:
    """Plot normalized light curve + ground truth vs. predicted 90-day flare probability."""
    src = str(source_df["source"].iloc[0])
    df = source_df.sort_values("time_MJD").copy()
    dates = mjd_to_datetime(df["time_MJD"])
    cutoff_dt = pd.to_datetime(train_end_mjd + 2400000.5, unit="D", origin="julian")
    purge_dt = pd.to_datetime((train_end_mjd - 90.0) + 2400000.5, unit="D", origin="julian")

    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(13, 7.0), sharex=True, gridspec_kw={"height_ratios": [1.35, 1.0]}
    )

    # --- Top Panel: Normalized Flux + Ground-Truth Indicators ---
    yerr = df["flux_error_norm"] if "flux_error_norm" in df.columns else None
    ax1.errorbar(
        dates,
        df["flux_norm"],
        yerr=yerr,
        fmt=".",
        ms=3.5,
        lw=0.6,
        alpha=0.65,
        color="#1f77b4",
        label="Normalized flux (F / F_q)",
    )
    ax1.axhline(1.0, color="grey", ls="--", lw=0.8, label="Quiescent baseline (1.0)")

    target_pos = df[TARGET_COL].to_numpy(dtype=int) == 1
    if target_pos.any():
        ax1.scatter(
            dates[target_pos],
            np.full(target_pos.sum(), -0.45),
            color="#d62728",
            s=11,
            marker="o",
            zorder=4,
            label="Flare in next 90d (target_flare_90d = 1)",
        )

    if "in_flare_now" in df.columns:
        active = df["in_flare_now"].to_numpy(dtype=int) == 1
        if active.any():
            ax1.scatter(
                dates[active],
                np.full(active.sum(), -1.05),
                color="#9467bd",
                s=10,
                marker="s",
                zorder=4,
                label="Active flare now (in_flare_now = 1)",
            )

    ax1.set_ylabel("Flux / Quiescent Flux")
    ax1.set_title(f"{src} — 90-Day Flare Forecast Timeline (Train vs. Held-Out Test Regime)")
    ax1.grid(True, alpha=0.25)

    # --- Bottom Panel: Predicted Probability vs. Ground-Truth 90-Day Target ---
    ax2.plot(
        dates,
        df["pred_prob_90d"],
        color="#111111",
        lw=1.1,
        label="Predicted P(flare in next 90d)",
    )
    ax2.axhline(
        threshold,
        color="#ff7f0e",
        ls="--",
        lw=1.1,
        label=f"Decision threshold ({threshold:.2f})",
    )

    y_true = df[TARGET_COL].to_numpy(dtype=int)
    for dt, flag in zip(dates, y_true):
        if flag == 1:
            ax2.axvspan(
                dt - pd.Timedelta(days=1.5),
                dt + pd.Timedelta(days=1.5),
                color="#d62728",
                alpha=0.14,
                lw=0,
            )
    ax2.fill_between([], [], [], color="#d62728", alpha=0.25, label="True target (target_flare_90d = 1)")

    alerts = df["pred_label_90d"].to_numpy(dtype=int) == 1
    if alerts.any():
        ax2.scatter(
            dates[alerts],
            df.loc[alerts, "pred_prob_90d"],
            color="#2ca02c",
            s=15,
            zorder=4,
            label=f"Alert triggered (>= {min_consecutive} consec. bins)",
        )

    ax2.set_ylim(-0.05, 1.05)
    ax2.set_ylabel("90d Flare Probability")
    ax2.set_xlabel("Date")
    ax2.grid(True, alpha=0.25)

    for ax in (ax1, ax2):
        ax.axvspan(purge_dt, cutoff_dt, color="#888888", alpha=0.18, label="90d purge gap (excluded)")
        ax.axvline(cutoff_dt, color="#000000", ls=":", lw=1.3, label="Test regime start (MJD 59910)")

    for ax in (ax1, ax2):
        handles, labels = ax.get_legend_handles_labels()
        by_label = dict(zip(labels, handles))
        ax.legend(by_label.values(), by_label.keys(), loc="upper left", fontsize=8.0, frameon=True, ncol=2)

    ax2.xaxis.set_major_locator(mdates.YearLocator(1))
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    plt.xticks(rotation=45)
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=250)
    plt.close(fig)
    print(f"Saved forecast timeline plot -> {out_path}")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", type=Path, default=Path("cleaned/forecast_90d_dataset.csv"))
    ap.add_argument("--out-dir", type=Path, default=Path("results/logistic_regression"))
    ap.add_argument("--plot-source", type=str, default="4FGL_J1048.4+7143",
                    help="Source ID to plot across train & test regimes (empty string to skip)")
    ap.add_argument("--train-end-mjd", type=float, default=59910.0)
    ap.add_argument("--beta", type=float, default=0.5,
                    help="F_beta weight for threshold selection (<1 favors precision; default: 0.5)")
    ap.add_argument("--min-consecutive-alerts", type=int, default=2,
                    help="Require N consecutive detections >= threshold before firing alert (default: 2)")
    ap.add_argument("--include-in-flare-now", action="store_true",
                    help="Include in_flare_now as an input feature (default: excluded for precursor focus)")
    ap.add_argument("--balanced", action="store_true",
                    help="Use class_weight='balanced' (default: None so predicted probabilities stay calibrated)")
    ap.add_argument("--cv-folds", type=int, default=5, help="GroupKFold splits across sources in train regime")
    args = ap.parse_args()

    df = pd.read_csv(args.dataset)
    df = df.replace([np.inf, -np.inf], np.nan)

    features = list(FEATURE_COLS)
    if args.include_in_flare_now and "in_flare_now" in df.columns:
        features.append("in_flare_now")
    features = [c for c in features if c in df.columns]

    # 1. Strict temporal regime split
    train_df = df[df["split"] == "train"].copy().reset_index(drop=True)
    train_df = train_df[train_df["in_flare_now"] == 0]
    test_df = df[df["split"] == "test"].copy().reset_index(drop=True)

    X_train, y_train = train_df[features], train_df[TARGET_COL].to_numpy(dtype=int)
    X_test, y_test = test_df[features], test_df[TARGET_COL].to_numpy(dtype=int)
    groups_train = train_df["source"].to_numpy()

    # 2. Preprocessing + L2 Logistic Regression pipeline (fit strictly on train regime)
    pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(
            l1_ratio=0.0,
            solver="lbfgs",
            max_iter=1000,
            class_weight="balanced" if args.balanced else None,
            random_state=42,
        )),
    ])

    n_splits = min(args.cv_folds, train_df["source"].nunique())
    cv = GroupKFold(n_splits=n_splits)
    search = GridSearchCV(
        pipe,
        param_grid={"clf__C": [0.001, 0.01, 0.1, 1.0, 10.0]},
        scoring="average_precision",
        cv=cv,
        n_jobs=-1,
        refit=True,
    )
    search.fit(X_train, y_train, groups=groups_train)
    best_model = search.best_estimator_
    best_c = search.best_params_["clf__C"]

    train_probs = best_model.predict_proba(X_train)[:, 1]
    opt_thresh = find_optimal_threshold(y_train, train_probs, beta=args.beta)
    train_preds = apply_persistence_filter(train_df, train_probs, opt_thresh, args.min_consecutive_alerts)

    test_probs = best_model.predict_proba(X_test)[:, 1]
    test_preds = apply_persistence_filter(test_df, test_probs, opt_thresh, args.min_consecutive_alerts)

    # 3. Evaluate on train and held-out test regimes
    metrics = [
        evaluate_subset("train_all", y_train, train_probs, train_preds, beta=args.beta),
        evaluate_subset("test_all", y_test, test_probs, test_preds, beta=args.beta),
    ]
    if "in_flare_now" in test_df.columns:
        quiet_mask = test_df["in_flare_now"].to_numpy(dtype=int) == 0
        if quiet_mask.any():
            metrics.append(
                evaluate_subset(
                    "test_quiescent_only (in_flare_now==0)",
                    y_test[quiet_mask],
                    test_probs[quiet_mask],
                    test_preds[quiet_mask],
                    beta=args.beta,
                )
            )
    metrics_df = pd.DataFrame(metrics)

    # Save test-set daily predictions
    test_out = test_df[["source", "time_MJD", "flux_norm", "in_flare_now", TARGET_COL]].copy()
    test_out["pred_prob_90d"] = test_probs
    test_out["pred_label_90d"] = test_preds

    per_source_rows = []
    for src, grp in test_out.groupby("source", sort=False):
        yt = grp[TARGET_COL].to_numpy(dtype=int)
        yp = grp["pred_prob_90d"].to_numpy(dtype=float)
        has_both = len(np.unique(yt)) > 1
        per_source_rows.append({
            "source": src,
            "n_test_days": len(grp),
            "test_pos_rate": float(yt.mean()),
            "mean_pred_prob": float(yp.mean()),
            "roc_auc": float(roc_auc_score(yt, yp)) if has_both else np.nan,
            "pr_auc": float(average_precision_score(yt, yp)) if has_both else np.nan,
            "brier_score": float(brier_score_loss(yt, yp)),
        })
    per_source_df = pd.DataFrame(per_source_rows)

    coefs = best_model.named_steps["clf"].coef_[0]
    coef_df = pd.DataFrame({
        "feature": features,
        "coef": coefs,
        "abs_coef": np.abs(coefs),
        "odds_ratio_per_1sd": np.exp(coefs),
    }).sort_values("abs_coef", ascending=False)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    metrics_df.to_csv(args.out_dir / "metrics_summary.csv", index=False)
    per_source_df.to_csv(args.out_dir / "per_source_test_metrics.csv", index=False)
    coef_df.to_csv(args.out_dir / "feature_coefficients.csv", index=False)
    test_out.to_csv(args.out_dir / "test_daily_predictions.csv", index=False, float_format="%.6g")

    print(
        f"Best C (GroupKFold PR-AUC): {best_c} | "
        f"Threshold (train F_{args.beta:g}-opt): {opt_thresh:.4f} | "
        f"Persistence: {args.min_consecutive_alerts} consec. bins\n"
    )
    print(metrics_df.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print("\nTest Set Classification Report (all test rows):")
    print(classification_report(y_test, test_preds, digits=4, zero_division=0))
    print("Top Standardized Logistic Regression Coefficients:")
    print(coef_df.head(12).to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    # 4. Plot full train + test timeline for the requested source
    if args.plot_source:
        src_df = df[df["source"] == args.plot_source].copy().reset_index(drop=True)
        if src_df.empty:
            print(f"\nWARNING: Source '{args.plot_source}' not found in {args.dataset}.")
        else:
            src_probs = best_model.predict_proba(src_df[features])[:, 1]
            src_df["pred_prob_90d"] = src_probs
            src_df["pred_label_90d"] = apply_persistence_filter(
                src_df, src_probs, opt_thresh, args.min_consecutive_alerts
            )
            plot_source_forecast(
                src_df,
                threshold=opt_thresh,
                min_consecutive=args.min_consecutive_alerts,
                train_end_mjd=args.train_end_mjd,
                out_path=args.out_dir / f"{args.plot_source}_forecast_timeline.png",
            )


if __name__ == "__main__":
    plt.switch_backend("Agg")
    main()
