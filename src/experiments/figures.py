"""Three figures for the write-up: skill with CIs, reliability, example light curve."""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

repo, exp = Path(sys.argv[1]), Path(sys.argv[2])
res = exp / "results"
fig_dir = exp / "figures"
fig_dir.mkdir(exist_ok=True)

BLUE, ORANGE, GREY = "#257de0", "#f47230", "#666666"
TEXT, GRID = "#191919", "#e6e6e6"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": GREY, "axes.labelcolor": TEXT,
                     "xtick.color": GREY, "ytick.color": GREY, "axes.spines.top": False,
                     "axes.spines.right": False, "figure.dpi": 150})
BEST = "Average (+ flare history)"

# ---------- Figure 1: Brier skill over climatology, with 95% source-bootstrap CI
t = pd.read_csv(res / "results_table.csv")
order = ["LightGBM", "LightGBM + flare history", "Hazard", "Hazard + flare history", "TCN",
         "Average (current)", BEST]
fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True, layout="constrained")
for ax, split in zip(axes, ["known sources", "unseen sources"]):
    d = t[t.test_set == split].set_index("model").loc[order]
    y = np.arange(len(order))[::-1]
    ax.axvline(0, color=GREY, lw=1, ls="--")
    ax.hlines(y, d.bss_ci_low, d.bss_ci_high, color=BLUE, lw=2, alpha=.45)
    ax.plot(d.brier_skill, y, "o", color=BLUE, ms=8, mec="white", mew=2)
    for yi, v in zip(y, d.brier_skill):
        ax.text(v, yi + .25, f"{v:.3f}", ha="center", va="bottom", fontsize=8, color=TEXT)
    ax.set_yticks(y, order)
    ax.set_title(split.capitalize(), loc="left", color=TEXT, fontsize=11)
    ax.set_xlabel("Brier skill over climatology (higher is better)")
    ax.grid(axis="x", color=GRID, lw=.8)
    ax.set_axisbelow(True)
fig.suptitle("All models beat climatology; the averaged model with flare history is strongest",
             x=0.01, ha="left", fontsize=12, color=TEXT)
fig.text(0.01, -0.04, "Dots: test-period Brier skill. Lines: 95% interval from resampling whole sources "
         "(2,000 draws). Dashed line: no better than each source's historical flare rate.",
         fontsize=8, color=GREY)
fig.savefig(fig_dir / "fig1_brier_skill.png", bbox_inches="tight")
plt.close(fig)

# ---------- Figure 2: reliability of the best model, known vs unseen
fig, ax = plt.subplots(figsize=(5.2, 4.8), layout="constrained")
ax.plot([0, 1], [0, 1], "--", color=GREY, lw=1)
ax.text(.62, .66, "perfect calibration", rotation=42, color=GREY, fontsize=8)
for split, colour, label in [("known", BLUE, "Known sources"), ("heldout", ORANGE, "Unseen sources")]:
    p = pd.read_csv(res / f"all_predictions_{split}.csv")
    bins = np.minimum((p[BEST] * 10).astype(int), 9)
    g = p.groupby(bins).agg(pred=(BEST, "mean"), obs=("target_flare_90d", "mean"), n=(BEST, "size"))
    g = g[g.n >= 50]
    ax.plot(g.pred, g.obs, "-o", color=colour, lw=2, ms=7, mec="white", mew=2, label=label)
    ax.text(g.pred.iloc[-1] + .015, g.obs.iloc[-1], label, color=TEXT, fontsize=8, va="center")
ax.set(xlim=(0, .7), ylim=(0, .7), xlabel="Predicted probability of a flare in the next 90 days",
       ylabel="Observed fraction that flared")
ax.grid(color=GRID, lw=.8)
ax.set_axisbelow(True)
ax.legend(frameon=False, loc="upper left")
ax.set_title("Calibration of the averaged model (+ flare history)", loc="left", fontsize=11, color=TEXT)
fig.text(0.01, -0.03, "Bins of width 0.1 with at least 50 test origins.", fontsize=8, color=GREY)
fig.savefig(fig_dir / "fig2_reliability.png", bbox_inches="tight")
plt.close(fig)

# ---------- Figure 3: example unseen source
SRC = "4FGL_J1104.4+3812"
p = pd.read_csv(res / "all_predictions_heldout.csv", dtype={"source": str})
p = p[p.source == SRC].sort_values("time_MJD")
obs = pd.read_csv(repo / "cleaned/forecast_90d_dataset.csv", dtype={"source": str},
                  usecols=["source", "time_MJD", "flux_norm"])
obs = obs[(obs.source == SRC) & (obs.time_MJD >= p.time_MJD.min())]
ev = pd.read_csv(repo / "cleaned/flares/events_bayesian-blocks.csv", dtype={"source": str})
ev = ev[(ev.source == SRC) & (ev.start_MJD >= p.time_MJD.min()) & (ev.start_MJD <= p.time_MJD.max() + 90)]
base = p.target_flare_90d.mean()

fig, (a1, a2) = plt.subplots(2, 1, figsize=(10, 5.2), sharex=True, height_ratios=[1, 1],
                             layout="constrained")
a1.plot(obs.time_MJD, obs.flux_norm, color=GREY, lw=1)
a1.set_ylabel("Normalised flux")
a2.plot(p.time_MJD, p[BEST], color=BLUE, lw=2, label="Forecast probability")
a2.plot(p.time_MJD, p["Climatology"], color=ORANGE, lw=2, ls="--", label="Climatology (pooled rate)")
a2.set_ylabel("P(flare onset in\nnext 90 days)")
a2.set_xlabel("Time (MJD)")
a2.legend(frameon=False, loc="upper right", fontsize=8)
for ax in (a1, a2):
    for s in ev.start_MJD:
        ax.axvline(s, color=TEXT, lw=1, ls=":")
    ax.grid(axis="y", color=GRID, lw=.8)
    ax.set_axisbelow(True)
a1.text(ev.start_MJD.iloc[0], a1.get_ylim()[1], " flare onset", fontsize=8, color=TEXT, va="top")
a1.set_title(f"Example unseen source ({SRC.replace('_', ' ')}): forecast vs flare onsets",
             loc="left", fontsize=11, color=TEXT)
fig.text(0.01, -0.04, "Test period only; the model never saw this source in training. One of the "
         "better-predicted unseen sources (within-source AUC 0.82), shown for illustration, not as a typical case.",
         fontsize=8, color=GREY)
fig.savefig(fig_dir / "fig3_example_source.png", bbox_inches="tight")
plt.close(fig)
print("done")
