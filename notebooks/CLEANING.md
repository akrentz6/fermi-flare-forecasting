# Data fetching and cleaning record

Script: `src/clean_lcr.py`. Input: raw LCR JSON files (3-day bins, photon flux,
fixed spectral index), one per source. 1,525 sources were requested from the LCR
API on 17 November 2026; 4 failed (listed in `failed.txt`), leaving 1,521. The raw
files are never edited; all cleaning and imputation are done in code. Processed
per-source files and `quality_report.csv` are written to `data/processed/`.

## 1. Look (what is one row?)
One row is one 3-day time bin for one source. Each raw file holds ~2,200 bins
with TS (detection strength), flux, flux error, flux upper limit, photon index,
fit status, and background terms. Valid flux measurements exist when `TS >= 4`,
`flux > 0`, and `flux_error > 0`; remaining non-detection bins have only a 95%
upper limit or missing/zero error, which we impute rather than discard.

## 2. Blanks & Non-Detections
Most "blanks" are not errors: a bin with no valid flux or zero flux error is a
non-detection (upper limit).
- **Decision:** Instead of dropping non-detections (`TS < 4`, `flux <= 0`, or
  `flux_error <= 0` / non-finite), we retain the time bins to preserve regular
  cadence for downstream modeling.
- **Imputation rule:** Non-detection bins are filled with `fill_val = 0.5 * min_flux`,
  where `min_flux` is the minimum valid detected flux for that source computed
  strictly within the training period (`time_MJD < train_end_mjd`, avoiding data
  leakage). Both `flux` and `flux_error` on imputed rows are set to `fill_val`.
- **Tracking:** A boolean `is_imputed` column flags every synthetic bin, and
  `gap_days` records the time spacing between consecutive kept rows.

## 3. Repeated rows
Rows are keyed by timestamp (`time_MET`) when the JSON is parsed, so each
timestamp appears at most once per source. Any duplicated timestamp in the raw
JSON is overwritten during dictionary construction.

## 4. Spelling
Source names come from one catalogue (4FGL-DR2) and are consistent. The API needs
spaces in names (`4FGL J0001.5+2113`); files are saved with underscores. The raw
JSON key typo `"fit_convergance"` is automatically normalised to `"fit_convergence"`.

## 5. Numbers and dates
- **Time:** NASA's MET (seconds) is converted to MJD (days):
  $\text{MJD} = 51910 + 7.428703703703703 \times 10^{-4} + \text{MET} / 86400$.
- **Flux & Error:** All values are stored as floats. Where raw entries contain
  `[time, lower, upper]` edges, the symmetric value is computed as
  $(\text{upper} - \text{lower}) / 2$.

## 6. Impossible or unusual values
Only hard physical outliers and failed fits are dropped; non-detections are kept and imputed:

| Rule | Action | Source of rule |
|---|---|---|
| `flux > 1e-4` $\text{ph cm}^{-2}\text{ s}^{-1}$ | Drop row | Reference paper (outlier cap) |
| `fit_convergence != 0` | Drop row (unless `--keep-nonconverged`) | Our addition (MINUIT failure) |
| `TS < 4` | Impute (`0.5 * min_flux`) & flag `is_imputed=True` | Our modification (preserves cadence) |
| `flux <= 0` or non-finite | Impute (`0.5 * min_flux`) & flag `is_imputed=True` | Our modification |
| `flux_error <= 0` or non-finite | Impute (`0.5 * min_flux`) & flag `is_imputed=True` | Our modification (handles collapsed errors) |

Open decision: very bright bins (`flux > 1e-4`) may be real flares, which is what we
want to forecast. The cap may be better as a flag than a deletion.

## 7. Normalisation
Flux and flux error are divided by each source's quiet-level flux $F_q$: the median
of the lowest 30% of fluxes in the training period (before `--train-end-mjd`,
default `59910.0`, to be agreed).
- Requires at least 30 training points (`MIN_TRAIN_POINTS = 30`); sources with fewer
  receive `F_q = NaN`.
- **Note / Limitation:** Because $F_q$ is computed on the post-imputation series,
  sources with >15% imputed bins in the training period will have $F_q$ anchored at
  the imputed floor (`0.5 * min_flux`).

## 8. Saved outputs and checks
- **Per-source CSVs:** `data/processed/<source>.csv` containing `source`, `time_MET`,
  `time_MJD`, `gap_days`, `is_imputed`, raw/imputed `flux` and `flux_error`, `F_q`,
  `flux_norm`, and `flux_error_norm`.
- **Quality report:** `data/processed/quality_report.csv` logging `n_raw`,
  `flux_above_cap`, `fit_not_converged`, `n_kept`, `n_imputed`, `min_valid_flux`,
  `imputed_flux_val`, `F_q`, `raw_min_gap_days`, and `median_gap_days` per source.
- **Combined dataset:** `cleaned/cleaned_min300.csv` generated downstream by
  `src/combine_selected.py` (orchestrated via `setup_data.py`).

