# Experiments: leakage-free flare-history features

These scripts test whether adding each source's flare history improves the 90-day
forecast. They call the existing code in `src/` and `src/models/` and do not change it.

## What was added

1. **Flare-history features** for each source at each forecast time: number of past
   flares, days since the last flare ended, and past flares per year.
2. **No leakage.** The flare dates in `cleaned/flares/` come from Bayesian Blocks fits
   on the full light curve, so they use future data. Here, Bayesian Blocks and the
   flare threshold are refitted every 15 days using only earlier data (same settings
   as `classify_flares.py`), and a forecast at time t only counts flares that had
   already ended.
3. **Five-fold cross-validation over sources**, so every source is tested once as unseen.
4. **Two simple-rule baselines**: "flare in the last 180 days" and "bright (flux_norm > 3)
   in the last 30 days".
5. **Placebo check**: training labels shifted in time within each source.

## How to run (from the repo root)

```bash
X=src/experiments
H=cleaned/forecast_90d_history.csv
python $X/causal_flare_history.py cleaned/forecast_90d_dataset.csv $H
python $X/run_lightgbm_history.py base    --input-csv $H --output-dir outputs/experiments
python $X/run_lightgbm_history.py history --input-csv $H --output-dir outputs/experiments
for k in 0 1 2 3 4; do
  python $X/run_cv.py base    $k --input-csv $H --output-dir outputs/experiments/cv
  python $X/run_cv.py history $k --input-csv $H --output-dir outputs/experiments/cv
done
python $X/rule_baselines.py $H outputs/experiments
python $X/placebo_check.py $H cleaned/forecast_90d_placebo.csv
python $X/run_lightgbm_history.py base --input-csv cleaned/forecast_90d_placebo.csv --output-dir outputs/placebo
```

The generated CSVs and `outputs/` folders are not committed; the scripts rebuild them.

## Results (Brier skill over climatology, 95% source-bootstrap interval)

| Model | Known sources | Unseen sources (5-fold CV) |
| --- | --- | --- |
| **LightGBM + flare history** | **0.097 (0.066 to 0.131)** | **0.108 (0.077 to 0.137)** |
| LightGBM, current features | 0.078 (0.047 to 0.114) | 0.087 (0.059 to 0.113) |
| Rule: flare in last 180 days | 0.059 (0.022 to 0.100) | 0.075 (0.053 to 0.096) |
| Rule: bright in last 30 days | 0.024 (-0.016 to 0.069) | 0.041 (0.028 to 0.053) |

Placebo (shifted labels): -0.014 on known sources and -0.005 on the default unseen set,
so the model's skill comes from real signal.

Also tried without a clear gain: photon-index features, year-long flux-activity
features, averaging LightGBM with the hazard model and TCN, and a 30-day horizon.
