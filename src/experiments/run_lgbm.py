"""Run the repo's LightGBM pipeline with a chosen feature set.

Usage: python run_lgbm.py <repo> <feature_set> [harness args...]
feature_set: base | photon | history | both
"""
import sys

repo, feature_set = sys.argv[1], sys.argv[2]
sys.argv = [sys.argv[0], *sys.argv[3:]]
sys.path.insert(0, f"{repo}/src/models")

from train_climatology import FEATURES, run  # noqa: E402
from train_lightgbm import fit_model  # noqa: E402

PHOTON = ["photon_index", "photon_index_mean_30d", "photon_index_mean_90d", "photon_index_hardening"]
HISTORY = ["n_past_flares", "days_since_last_flare", "past_flares_per_year"]
extra = {"base": [], "photon": PHOTON, "history": HISTORY, "both": PHOTON + HISTORY}[feature_set]

run(f"lightgbm_{feature_set}", FEATURES + extra, fit_model)
