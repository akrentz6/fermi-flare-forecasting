import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd

if __package__:
    from .train_climatology import uncertainty
else:
    from train_climatology import uncertainty


def summarize_unseen_runs(run_dirs: list[Path], out_csv: Path, seed: int = 42, draws: int = 1000) -> pd.DataFrame:
    discovered = {}
    for base in run_dirs:
        if not base.exists():
            continue
        for metrics_file in sorted(base.rglob("unseen/metrics.json")):
            model_dir = metrics_file.parents[1].name
            task = "TRIGGER" if model_dir.endswith("_trigger") else ("WATCH" if model_dir.endswith("_watch") else None)
            if task is None:
                continue
            model = model_dir.removesuffix("_trigger").removesuffix("_watch")
            discovered[(task, model)] = (
                json.loads(metrics_file.read_text()),
                metrics_file.with_name("predictions.csv"),
            )

    rows = []
    for task in ("WATCH", "TRIGGER"):
        target_col = "target_watch_90d" if task == "WATCH" else "target_trigger_onset_45d"
        task_entries = {m: discovered[(t, m)] for (t, m) in discovered if t == task}
        if not task_entries:
            continue

        # Use first available model directory for the shared climatology baseline
        first_metrics, first_pred_path = next(iter(task_entries.values()))
        first_pred = pd.read_csv(first_pred_path)
        n_origins = len(first_pred)
        n_sources = int(first_pred["source"].nunique())
        n_quiet = int((first_pred["in_flare_now"] == 0).sum()) if "in_flare_now" in first_pred else n_origins

        xgb_pred = None
        if "xgboost" in task_entries:
            xgb_df = pd.read_csv(task_entries["xgboost"][1])
            xgb_pred = xgb_df["xgboost"].to_numpy()

        model_order = ["climatology", "xgboost", "lightgbm", "discrete_hazard", "logistic_regression", "random_forest", "tcn"]
        all_models = [m for m in model_order if m == "climatology" or m in task_entries]
        for m in task_entries:
            if m not in all_models:
                all_models.append(m)

        for model in all_models:
            if model == "climatology":
                m_dict = first_metrics["climatology"]
                pred_df = first_pred
            else:
                m_dict, pred_path = task_entries[model]
                pred_df = pd.read_csv(pred_path)

            pooled = m_dict["pooled"]
            quiet = m_dict.get("quiescent", {})
            alerts = m_dict.get("alerts", {})
            test_alerts = alerts.get("test", {})

            gain, ci_lo, ci_hi = np.nan, np.nan, np.nan
            if model != "climatology" and xgb_pred is not None:
                if model == "xgboost":
                    gain, ci_lo, ci_hi = 0.0, 0.0, 0.0
                else:
                    y_arr = pred_df[target_col].to_numpy()
                    p_arr = pred_df[model].to_numpy()
                    clim_arr = pred_df["climatology"].to_numpy()
                    base_bs = float(np.mean((y_arr - clim_arr) ** 2))
                    xgb_skill = 1.0 - float(np.mean((y_arr - xgb_pred) ** 2)) / base_bs
                    mod_skill = 1.0 - float(np.mean((y_arr - p_arr) ** 2)) / base_bs
                    gain = mod_skill - xgb_skill
                    boot = uncertainty(
                        pred_df.rename(columns={target_col: "target"}),
                        p_arr,
                        xgb_pred,
                        seed=seed,
                        draws=draws,
                    )
                    if boot.get("paired_brier_difference"):
                        ci_lo = -boot["paired_brier_difference"][1] / base_bs
                        ci_hi = -boot["paired_brier_difference"][0] / base_bs

            rows.append(
                {
                    "task": task,
                    "model": model,
                    "origins": n_origins,
                    "sources": n_sources,
                    "quiescent_origins": n_quiet,
                    "prevalence": pooled["prevalence"],
                    "brier": pooled["brier"],
                    "brier_skill": pooled["brier_skill"],
                    "average_precision": pooled["average_precision"],
                    "roc_auc": pooled["roc_auc"],
                    "quiescent_brier": quiet.get("brier", np.nan),
                    "quiescent_brier_skill": quiet.get("brier_skill", np.nan),
                    "quiescent_average_precision": quiet.get("average_precision", np.nan),
                    "quiescent_roc_auc": quiet.get("roc_auc", np.nan),
                    "brier_skill_gain_vs_xgboost": gain,
                    "gain_ci_low": ci_lo,
                    "gain_ci_high": ci_hi,
                    "calibration_false_alert_budget": alerts.get("budget_false_alerts_per_source_year", np.nan),
                    "monitored_source_years": test_alerts.get("monitored_source_years", np.nan),
                    "alert_episodes": test_alerts.get("episodes", np.nan),
                    "eligible_onsets": test_alerts.get("eligible_onsets", np.nan),
                    "warned": test_alerts.get("distinct_onsets_warned", np.nan),
                    "warned_at_least_7d": round(test_alerts["fraction_warned_7d"] * test_alerts["eligible_onsets"])
                    if test_alerts.get("fraction_warned_7d") is not None
                    else np.nan,
                    "fraction_warned": test_alerts.get("fraction_warned", np.nan),
                    "median_lead_days": test_alerts.get("median_lead_days", np.nan),
                    "false_alerts_per_source_year": test_alerts.get("false_alerts_per_source_year", np.nan),
                }
            )

    df_out = pd.DataFrame(rows)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df_out.to_csv(out_csv, index=False)
    print(f"Saved updated source-CV summary ({len(df_out)} rows) -> {out_csv}")
    return df_out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--outputs-dir", type=Path, default=Path("outputs"))
    ap.add_argument("--out-csv", type=Path, default=Path("results/watch_trigger_source_cv.csv"))
    args = ap.parse_args()
    summarize_unseen_runs([args.outputs_dir], args.out_csv)
