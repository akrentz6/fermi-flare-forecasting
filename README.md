# Forecasting gamma-ray flares in Fermi-LAT sources

Project for UCL Data Science Society Project Labs (2026/27).

## Goal
Predict when a gamma-ray source will become unusually bright (a flare), using
time-series forecasting on Fermi-LAT light curves, and test whether a model works
on sources it has not seen. This extends the approach of arXiv 2605.07680
(Shah & Akbar), which tested one source only.

## Documentation
Follow the [notebooks](notebooks/) to see a project walkthrough with useful plots and tables.

## Data
Fermi-LAT Light Curve Repository (LCR), NASA: flux in 3-day bins since 2008 for
~1,500 variable sources. Downloaded through the LCR backend interface, using the
request format from NASA's own example script.
https://fermi.gsfc.nasa.gov/ssc/data/access/lat/lcr/about.html

The cleaned snapshot can be found under `cleaned/`, the raw data must be downloaded locally.

## Setup
Run from the repo root with Python 3.12:

```sh
python -m pip install -r requirements.txt
```

## Data setup pipeline
1. Run [`install_dataset.py`](install_dataset.py) to rebuild the cleaned snapshot. It downloads the Fermi catalogue and light curves, applies quality cuts, and normalizes flux using data before MJD 59910.
2. Run [`create_training_dataset.py`](create_training_dataset.py) to fit Bayesian Blocks, label flares, and build `cleaned/forecast_90d_dataset.csv`. It contains features and targets for 90-day onset, 90-day WATCH, and 45-day TRIGGER.

## Scripts
| Script | Purpose |
| --- | --- |
| `src/make_source_list.py`, `src/download_lcr.py` | Select catalogue sources and download light curves. |
| `src/clean_lcr.py`, `src/combine_selected.py`, `src/summarise_report.py` | Clean the data, select sources, and summarize quality cuts. |
| `src/segment_light_curves.py`, `src/classify_flares.py` | Fit segments and label flare intervals. |
| `src/compare_segmentations.py` | Compare all six segmentation methods. |
| `src/build_forecast_dataset.py` | Build forecast features, targets, and the time-based split. |
| `src/models/train_climatology.py` | Run the climatology baseline and shared evaluation for known and unseen sources. |
| `src/models/train_simple_models.py` | Train logistic regression or random forest. |
| `src/models/train_lightgbm.py`, `src/models/xgboost_forecast.py`, `src/models/train_discrete_hazard.py`, `src/models/train_tcn.py` | Train the other forecasting models. Use `--help` to see which tasks each supports. |
| `src/models/compare_models_and_regimes.py` | Compare WATCH and TRIGGER performance across source activity groups. |
| `src/visualise_forecasts.py` | Plot and explore saved forecasts. |

## AI assistance
AI tools (Claude by Anthropic) were used to clarify technical concepts, understand errors, and review code. All scripts, analytical decisions, testing, and final results were independently developed and verified by the team.

## Licence
MIT (see `LICENSE`).
