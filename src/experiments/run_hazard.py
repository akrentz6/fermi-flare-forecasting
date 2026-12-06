"""Run the repo's discrete hazard pipeline with an optional flare-history feature set.

Usage: python run_hazard.py <repo> <base|history> [harness args...]
"""
import sys

repo, feature_set = sys.argv[1], sys.argv[2]
sys.argv = [sys.argv[0], *sys.argv[3:]]
sys.path.insert(0, f"{repo}/src/models")

from train_climatology import run  # noqa: E402
from train_discrete_hazard import FEATURES, fit_model  # noqa: E402

HISTORY = ["n_past_flares", "days_since_last_flare", "past_flares_per_year"]
extra = {"base": [], "history": HISTORY}[feature_set]

run(f"discrete_hazard_{feature_set}", FEATURES + extra, fit_model)
