# Feature Engineering & Target Construction Record

**Script:** `src/build_forecast_dataset.py`  
**Inputs:** `cleaned/cleaned_min300.csv` (all observations, including imputed bins) and `cleaned/flares/events_<method>.csv` (default: `events_bayesian-blocks.csv`)  
**Output:** `cleaned/forecast_90d_dataset.csv`  
**Prediction Horizon:** $H = 90.0\text{ days}$ (`HORIZON_DAYS = 90.0`)

---

## 1. Granularity & Grouping Strategy
* **Unit of observation (one row):** A single 3-day time bin $(s, t_i)$ for source $s$ at timestamp `time_MJD` $= t_i$.
* **Per-source isolation:** Although the script reads the combined multi-source table (`cleaned_min300.csv`), all rolling windows, cadence trackers, and flare labels are computed strictly inside `groupby("source")` after sorting chronologically by `time_MJD`. This guarantees zero cross-source contamination.
* **Retention of imputed bins:** Unlike earlier detection-only workflows, all rows (both real detections `ts >= 4` and constant-imputed floor bins `is_imputed == True`) are retained so every feature reflects a continuous, regular 3-day observational grid.

---

## 2. Point-in-Time & Cadence Features (Causal at $t_i$)
All point-in-time features use only measurements available at or before $t_i$:

| Feature Name | Formula / Logic | Rationale |
| :--- | :--- | :--- |
| `flux_norm` | $\text{flux} / F_q$ *(from cleaning step)* | Dimensionless flux scaled to the source's training-period quiescent level $F_q$, making faint and bright sources comparable. |
| `flux_error_norm` | $\text{flux\_error} / F_q$ *(from cleaning step)* | Dimensionless measurement uncertainty (or upper-limit proxy error on imputed bins). |
| `log_flux_norm` | $\log_{10}(\max(\text{flux\_norm}, 10^{-6}))$ | Compresses heavy right-tailed gamma-ray flare spikes spanning orders of magnitude into a well-behaved scale for linear and tree-based models; clamped at $10^{-6}$ to prevent $-\infty$. |
| `snr` | $\text{flux} / \text{flux\_error}$ (with `0` replaced by `NaN`) | Signal-to-noise ratio distinguishing high-significance detections from imputed floor bins (where `flux == flux_error`, yielding $\text{SNR} = 1.0$). |
| `is_imputed_int` | `int(is_imputed)` ($1$ if imputed, $0$ if detected) | Explicit binary indicator telling the model whether the current bin's flux is a real detection (`TS >= 4`) or a synthetic $0.5 \times \text{min\_flux}$ fill. |
| `days_since_last_det` | $t_i - t_{\text{last\_det}}$, with leading pre-detection bins filled with `9999.0` | Measures dormancy duration since the last real detection (`0.0` on detected bins, growing by $+3.0\text{ d}$ per consecutive non-detection). Leading bins before a source's first-ever detection use the sentinel value `9999.0` ($\approx 27.4\text{ years}$, longer than the Fermi mission) to represent long dormancy without introducing `NaN`s. |
| `in_flare_now` | $1$ if $\exists$ event with $\text{start\_MJD} \le t_i \le \text{end\_MJD}$, else $0$ | Captures whether the source is already inside an ongoing flare at decision time $t_i$ (useful because active blazars frequently exhibit clustered or multi-peaked flare episodes). |

---

## 3. Multi-Scale Trailing Rolling Features (Lookback Windows)
To capture short-, medium-, and long-term source behavior without leaking future observations, five summary statistics are computed over three strictly causal trailing time intervals $[t_i - W, t_i]$ for $W \in \{15, 30, 90\}\text{ days}$ (using `np.searchsorted(t, t - win, side="left")` inclusive of $t_i$):

| Feature Template | Windows | Computation | Physical / Modeling Purpose |
| :--- | :--- | :--- | :--- |
| `flux_norm_mean_{W}d` | `15d`, `30d`, `90d` | $\frac{1}{n_W}\sum_{k \in W} \text{flux\_norm}_k$ | Average activity level over the trailing $W$ days. |
| `flux_norm_max_{W}d` | `15d`, `30d`, `90d` | $\max_{k \in W} \text{flux\_norm}_k$ | Peak brightness reached during the trailing $W$ days (captures recent spikes even if the current bin has dipped). |
| `flux_norm_std_{W}d` | `15d`, `30d`, `90d` | $\text{std}_{k \in W}(\text{flux\_norm}_k)$ (`0.0` if $n_W \le 1$) | Short- to medium-term flux variability/flickering prior to $t_i$. |
| `det_frac_{W}d` | `15d`, `30d`, `90d` | $1 - \frac{1}{n_W}\sum_{k \in W} \text{is\_imputed\_int}_k$ | Duty cycle of real detections (`TS >= 4`) in the trailing window; prevents constant-imputed floors from masking rising sub-threshold activity. |
| `flux_trend_{W}d` | `15d`, `30d`, `90d` | $\frac{\text{flux\_norm}_{\text{last}} - \text{flux\_norm}_{\text{first}}}{t_{\text{last}} - t_{\text{first}}}$ (`0.0` if $n_W < 2$) | Net rate of brightening or fading across the trailing $W$-day window ($\text{day}^{-1}$). |

### Cross-Scale Interaction Feature
* **`flux_ratio_15d_to_90d`:** Defined as $\text{flux\_norm\_mean}_{15\text{d}} / \text{flux\_norm\_mean}_{90\text{d}}$ (with zero denominators replaced by `NaN`). Values $> 1.0$ indicate recent short-term brightening relative to the source's 3-month baseline.

---

## 4. Target Definition (`target_flare_90d`)
* **Binary classification target:**
  $$\text{target\_flare\_90d}(s, t_i) = \begin{cases} 1 & \text{if } \exists \text{ flare event with } t_i < \text{start\_MJD} \le t_i + 90.0 \\ 0 & \text{otherwise} \end{cases}$$
* **Onset-focused formulation:** Using strict inequality $\text{start\_MJD} > t_i$ specifically trains the classifier to predict **new flare onsets** occurring within the next 90 days rather than merely persisting an already-active flare (`in_flare_now` is provided separately as an input feature).
* **Zero-flare sources:** Sources present in `cleaned_min300.csv` that have no flare events in `events_*.csv` are retained as negative examples (`target_flare_90d = 0` across all valid bins).

---

## 5. Right-Censoring & Leakage-Free Train/Test Splitting
To prevent temporal data leakage across the 90-day forecast horizon, two boundary exclusions are applied:

1. **Right-Censoring Tail Drop (`time_MJD <= t_max - 90.0`):**  
   The final 90 days of each source's light curve are removed because their forward window $(t_i, t_i + 90]$ extends beyond the end of the dataset, making it impossible to verify whether a flare occurred in the unobserved future.
2. **90-Day Purge Gap Before `train_end_mjd` (`59910.0`):**  
   Rows are partitioned into three disjoint time regions:
   * **`train` (`time_MJD < 59820.0`, i.e., `< train_end_mjd - 90`):** Both the input features ($\le t_i$) and the full 90-day forward target window $(t_i, t_i + 90]$ lie strictly inside the training period (`< 59910.0`).
   * **`purge_gap` (`59820.0 <= time_MJD < 59910.0`):** Dropped from the dataset because these timestamps sit in the training period while their 90-day target windows overlap into the held-out test period, which would leak test-set flare labels into training.
   * **`test` (`time_MJD >= 59910.0`):** Strictly held-out evaluation period (up to `t_max - 90.0`).