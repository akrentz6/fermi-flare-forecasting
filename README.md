# Forecasting gamma-ray flares in Fermi-LAT sources

Project for UCL Data Science Society Project Labs (2026/27).

## Goal
Predict when a gamma-ray source will become unusually bright (a flare), using
time-series forecasting on Fermi-LAT light curves, and test whether a model works
on sources it has not seen. This extends the approach of arXiv 2605.07680
(Shah & Akbar), which tested one source only.

## Data
Fermi-LAT Light Curve Repository (LCR), NASA: flux in 3-day bins since 2008 for
~1,500 variable sources. Downloaded through the LCR backend interface, using the
request format from NASA's own example script.
https://fermi.gsfc.nasa.gov/ssc/data/access/lat/lcr/about.html

Data are not stored in this repo. Download them with the scripts, or ask the team
for the shared snapshot (downloaded 17 November 2026).

## Status
- Done: source list, download of 1,521 sources, cleaning and normalisation.
- Done: segmentation and flare labelling (Bayesian Blocks events used for targets).
- Done: 90-day forecast dataset with causal rolling features.
- Done: climatology, LightGBM, discrete-time hazard and TCN models, evaluated on
  known and unseen sources (test period from MJD 59910).
- In progress: flare-history features, model averaging, leakage check
  (see `src/experiments/`).

## How to run
Python 3.13 with the packages in `requirements.txt`. Run from the repo root.

1. Install packages: `python -m pip install -r requirements.txt`
## Data Setup Pipeline (`install_dataset.py`)

Automates the end-to-end download and preprocessing of Fermi-LAT Light Curve Repository (LCR) data into a single cleaned dataset:

* **0. Catalog Download:** Creates the required directories (`data/`, `data/raw/`, `data/processed/`, `cleaned/`) and downloads the Fermi 10-year source catalog (`gll_psc_v27.fit`) if not already present.
* **1. Source Extraction (`make_source_list.py`):** Parses the FITS catalog to generate a list of target sources in `data/sources.txt`.
* **2. Light Curve Download (`download_lcr.py`):** Fetches raw JSON light curves for each source into `data/raw/`.
* **3. Cleaning & Normalization (`clean_lcr.py`):** Applies quality cuts, normalizes fluxes using the training window (`MJD < 59910`), and outputs per-source CSVs plus `quality_report.csv` in `data/processed/`.
* **4. Dataset Merging (`combine_selected.py`):** Filters for sources with at least 300 detections and combines them into `cleaned/cleaned_min300.csv`.

The classifier uses the same raw-flux threshold for all six methods and the
observed-bin reference. It estimates the threshold from observations before
MJD 59910 by taking the larger of the 70th percentile and the mean plus three
population standard deviations of the lowest 40% of training fluxes (rounded
down to a whole number of observations, with at least one).

Join continuous above-threshold intervals first, keep runs of at least nine
days, then merge qualifying events separated by at most nine days. Spacing
greater than nine days between observation centres breaks coverage and
prevents merging across that gap. Events are identified separately on each
side of the cutoff. Training labels use training-only fits. Held-out labels
use the full-series fits for retrospective evaluation.
Use `--help` to change the cutoff, threshold parameters,
timing rules, and plot count.

Under `cleaned/flares/`, the classifier saves an event CSV per method,
observation labels, a sensitivity CSV, and comparison plots. Observation
labels mark membership in the final merged event, with blanks where no
classification is available. The `reference/` directory contains separate
outputs for the original 3-day observation bins. This baseline is for
comparison only. The sensitivity CSV reports flare counts, changes against
the configured definition, and onset MJDs. The two alternatives vary the
quantile and quiet fraction by five percentage points and the sigma
multiplier by 0.5 in each direction, within their valid ranges.

The threshold is an exploratory definition of a flare. Fix the definition
independently of forecasting performance and interpret it descriptively.

## Scripts
| Script | Purpose |
|---|---|
| `src/make_source_list.py` | Lists sources with variability index > 21.67 (LCR sample) |
| `src/download_lcr.py` | Downloads raw light curves as JSON |
| `src/clean_lcr.py` | Quality cuts, gap recording, normalisation, quality report |
| `src/summarise_report.py` | Totals across sources from the quality report |
| `src/segment_light_curves.py` | Per-source segmentation |
| `src/classify_flares.py` | Shared flare labels, observed-bin reference, and threshold sensitivity |
| `src/probe_api.py` | Diagnostic: tests which name format and cadence the API accepts |

## Things to know
- The API accepts source names with spaces only. Cadence `daily` returns 3-day bins.
- 4 catalogue sources (names ending in "e", extended sources) have no light curve.
- Most sources are faint: only ~8% of their bins are detections after cleaning.

## Documentation
- `notebooks/PROJECT_LOG.md`: full project history and open decisions
- `notebooks/CLEANING.md`: every cleaning decision with row counts

## AI assistance
AI tools (Claude by Anthropic) were used to clarify technical concepts, understand errors, and review code. All scripts, analytical decisions, testing, and final results were independently developed and verified by the team.

## Licence
MIT (see `LICENSE`).
