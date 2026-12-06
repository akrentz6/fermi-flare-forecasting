# Experiments: flare-history features and model averaging

These scripts reuse the harness in `src/models/` unchanged (same seed, folds,
calibration block and test split). Run them from the repo root. `<out>` is any
folder outside the checkout, or one under `outputs/`.

1. Add photon-index and flare-history features to the forecast dataset:
   `python src/experiments/add_features.py . <out>/data/forecast_plus.csv`
2. LightGBM with a chosen feature set (`base`, `photon`, `history` or `both`):
   `python src/experiments/run_lgbm.py . history --input-csv <out>/data/forecast_plus.csv --output-dir <out>/out`
3. Hazard model (`base` or `history`):
   `python src/experiments/run_hazard.py . history --input-csv <out>/data/forecast_plus.csv --output-dir <out>/out`
4. Score every model plus two averaged models (LightGBM + hazard + TCN). Needs the
   `base` and `history` runs of both scripts and the repo's TCN outputs:
   `python src/experiments/results_table.py . <out>`
5. Figures (Brier skill with intervals, calibration, an example unseen source):
   `python src/experiments/figures.py . <out>`

Flare-history features count only flares that ended before each forecast time.
Flare boundaries still come from Bayesian Blocks fits that used later data, so
these results may be slightly optimistic until the fits are redone with data up
to each cut-off.
