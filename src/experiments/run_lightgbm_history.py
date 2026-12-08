"""Run the team's LightGBM model with or without the flare-history features.

Usage (from the repo root):
    python src/experiments/run_lightgbm_history.py history \
        --input-csv cleaned/forecast_90d_history.csv --output-dir outputs/experiments
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "models"))
from train_climatology import FEATURES, run
from train_lightgbm import fit_model

HISTORY = ["n_past_flares", "days_since_last_flare", "past_flares_per_year"]

feature_set = sys.argv.pop(1)
extra = {"base": [], "history": HISTORY}[feature_set]
run(f"lightgbm_{feature_set}", FEATURES + extra, fit_model)
