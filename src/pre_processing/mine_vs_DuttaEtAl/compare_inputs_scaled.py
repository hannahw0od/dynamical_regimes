"""Compare mine vs Dutta et al on STANDARDISED terms (each file scaled by its own mean/std,
as StandardScaler does before UMAP).

Run (needs numpy, pandas, scipy, matplotlib, e.g. `module load jaspy`):
    python compare_inputs_scaled.py
    python compare_inputs_scaled.py --mine /path/to/500hPa.csv

Saves next to this script: stats_scaled_<tag>.csv, hists_scaled_<tag>.png,
corr_diff_scaled_<tag>.png, qq_scaled_<tag>.png. Opens windows only if a display exists.
"""
import argparse
import os

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp, wasserstein_distance

p = argparse.ArgumentParser()
p.add_argument("--mine", default="/home/users/hjwood/hwood/era5_budget_pentads/csv_coarse/era5_pentad_3deg_200hPa.csv")
p.add_argument("--dutta", default="/home/users/hjwood/hwood/dynamical_regimes/init_data/era/era5_pentad_isca_grid_ageo_dataframe.csv")
p.add_argument("--no-show", action="store_true")
args = p.parse_args()

import matplotlib
show = not args.no_show and bool(os.environ.get("DISPLAY"))
if not show:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = os.path.dirname(os.path.abspath(__file__))
tag = os.path.basename(args.mine).replace(".csv", "")

# ---- load + standardise ----
m = pd.read_csv(args.mine)
d = pd.read_csv(args.dutta)
print(f"rows: mine={len(m)}  dutta={len(d)}")
cols = [c for c in m.columns if c in d.columns and c not in ("dudt", "ageostrophic")]
print(f"{len(cols)} columns: {cols}\n")
m, d = m[cols].dropna(), d[cols].dropna()
ms = (m - m.mean()) / m.std(ddof=0)   # ddof=0 matches sklearn StandardScaler
ds = (d - d.mean()) / d.std(ddof=0)

# ---- per-term stats on scaled data ----
rng = np.random.default_rng(0)
n = min(len(ms), len(ds), 100_000)
qs = [0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99]
rows = []
for c in cols:
    x, y = ms[c].to_numpy(), ds[c].to_numpy()
    xi, yi = rng.choice(x, n, replace=False), rng.choice(y, n, replace=False)
    r = dict(term=c,
             skew_m=pd.Series(x).skew(), skew_d=pd.Series(y).skew(),
             kurt_m=pd.Series(x).kurt(), kurt_d=pd.Series(y).kurt(),
             KS=ks_2samp(xi, yi).statistic, W1=wasserstein_distance(xi, yi))
    for q in qs:
        r[f"q{int(q*100):02d}_diff"] = np.quantile(x, q) - np.quantile(y, q)  # mine - dutta
    rows.append(r)
df = pd.DataFrame(rows).set_index("term")
pd.set_option("display.width", 200, "display.max_columns", 30, "display.float_format", "{:.3f}".format)
print("Scaled-data comparison (quantile diffs are mine - dutta, in std units):")
print(df)
df.to_csv(os.path.join(OUT, f"stats_scaled_{tag}.csv"))

# ---- histograms of scaled data ----
k = int(np.ceil(len(cols) / 4))
fig1, axs = plt.subplots(k, 4, figsize=(16, 3 * k))
for axi, c in zip(axs.ravel(), cols):
    lo, hi = np.quantile(np.r_[ms[c], ds[c]], [0.005, 0.995])
    axi.hist(ms[c], 100, range=(lo, hi), density=True, alpha=.5, label="mine")
    axi.hist(ds[c], 100, range=(lo, hi), density=True, alpha=.5, label="dutta")
    axi.set_title(c, fontsize=9)
    axi.set_xlabel("standardised value", fontsize=7)
axs.ravel()[0].legend()
fig1.tight_layout()
fig1.savefig(os.path.join(OUT, f"hists_scaled_{tag}.png"), dpi=130)

# ---- correlation difference (note: identical to the raw one, correlation is scale-invariant) ----
diff = np.corrcoef(ms.to_numpy().T) - np.corrcoef(ds.to_numpy().T)
print(f"\nmax |corr_mine - corr_dutta|: {np.abs(diff).max():.3f}  (same as raw data)")
fig2, ax = plt.subplots(figsize=(8, 7))
im = ax.imshow(diff, cmap="RdBu_r", vmin=-0.5, vmax=0.5)
ax.set_xticks(range(len(cols))); ax.set_xticklabels(cols, rotation=90)
ax.set_yticks(range(len(cols))); ax.set_yticklabels(cols)
fig2.colorbar(im, label="corr_mine - corr_dutta")
fig2.tight_layout()
fig2.savefig(os.path.join(OUT, f"corr_diff_scaled_{tag}.png"), dpi=130)

# ---- Q-Q plots on scaled data (points on the 1:1 line = same shape) ----
pq = np.linspace(0.001, 0.999, 500)
fig3, axs = plt.subplots(k, 4, figsize=(16, 3.2 * k))
for axi, c in zip(axs.ravel(), cols):
    qm, qd = np.quantile(ms[c], pq), np.quantile(ds[c], pq)
    axi.plot(qd, qm, ".", ms=2)
    lim = [min(qd.min(), qm.min()), max(qd.max(), qm.max())]
    axi.plot(lim, lim, "k--", lw=.8)
    axi.set_title(c, fontsize=9)
    axi.set_xlabel("dutta quantile", fontsize=7); axi.set_ylabel("mine quantile", fontsize=7)
fig3.tight_layout()
fig3.savefig(os.path.join(OUT, f"qq_scaled_{tag}.png"), dpi=130)

print(f"\nsaved to {OUT}: stats_scaled_{tag}.csv, hists_scaled_{tag}.png, "
      f"corr_diff_scaled_{tag}.png, qq_scaled_{tag}.png")
if show:
    plt.show()
else:
    print("no display available: copy the PNGs to your Mac (scp) to view them")
