"""Compare distributions of the 12 budget terms: mine vs Dutta et al.

Run from the terminal (needs numpy, pandas, scipy, matplotlib, e.g. `module load jaspy`):
    python compare_inputs.py
    python compare_inputs.py --mine /path/to/500hPa.csv
Figures are always saved as PNGs next to this script; they are also shown in a
window if a display is available (e.g. ssh -X). Use --no-show to skip the window.
"""
import argparse
import os

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp, wasserstein_distance

p = argparse.ArgumentParser()
p.add_argument("--mine", default="/home/users/hjwood/hwood/era5_budget_pentads/csv_coarse/era5_pentad_3deg_200hPa.csv")
p.add_argument("--dutta", default="/home/users/hjwood/hwood/dynamical_regimes/init_data/era/era5_pentad_isca_grid_ageo_dataframe.csv")
p.add_argument("--no-show", action="store_true", help="only save PNGs, don't open windows")
args = p.parse_args()

import matplotlib
show = not args.no_show and bool(os.environ.get("DISPLAY"))
if not show:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = os.path.dirname(os.path.abspath(__file__))
tag = os.path.basename(args.mine).replace(".csv", "")

# ---- load ----
m = pd.read_csv(args.mine)
d = pd.read_csv(args.dutta)
print(f"rows: mine={len(m)}  dutta={len(d)}")
print(f"NaNs: mine={int(m.isna().sum().sum())}  dutta={int(d.isna().sum().sum())}")

# the 12 terms = common columns minus dudt and ageostrophic (edit if your ensembles use a different set)
cols = [c for c in m.columns if c in d.columns and c not in ("dudt", "ageostrophic")]
print(f"{len(cols)} columns: {cols}\n")
m, d = m[cols].dropna(), d[cols].dropna()

# ---- per-term stats ----
rng = np.random.default_rng(0)
n = min(len(m), len(d), 100_000)  # subsample so KS/Wasserstein stay fast
qs = [0.01, 0.25, 0.5, 0.75, 0.99]
rows = []
for c in cols:
    x, y = m[c].to_numpy(), d[c].to_numpy()
    xs, ys = (x - x.mean()) / x.std(), (y - y.mean()) / y.std()  # each scaled by itself, as StandardScaler does
    xi, yi = rng.choice(xs, n, replace=False), rng.choice(ys, n, replace=False)
    r = dict(term=c, mean_m=x.mean(), mean_d=y.mean(), std_m=x.std(), std_d=y.std(),
             std_ratio=x.std() / y.std(),
             KS_scaled=ks_2samp(xi, yi).statistic,
             W1_scaled=wasserstein_distance(xi, yi))
    for q in qs:
        r[f"q{int(q*100):02d}_m"] = np.quantile(x, q)
        r[f"q{int(q*100):02d}_d"] = np.quantile(y, q)
    rows.append(r)

df = pd.DataFrame(rows).set_index("term")
pd.set_option("display.width", 200, "display.max_columns", 30, "display.float_format", "{:.4g}".format)
print(df[["mean_m", "mean_d", "std_m", "std_d", "std_ratio", "KS_scaled", "W1_scaled"]])
print("\nQuantiles (m = mine, d = dutta):")
print(df[[c for c in df.columns if c.startswith("q")]])
df.to_csv(os.path.join(OUT, f"stats_{tag}.csv"))

# ---- correlation difference ----
cm, cd = np.corrcoef(m.to_numpy().T), np.corrcoef(d.to_numpy().T)
diff = cm - cd
print(f"\nmax |corr_mine - corr_dutta|: {np.abs(diff).max():.3f}")

fig1, ax = plt.subplots(figsize=(8, 7))
im = ax.imshow(diff, cmap="RdBu_r", vmin=-0.5, vmax=0.5)
ax.set_xticks(range(len(cols))); ax.set_xticklabels(cols, rotation=90)
ax.set_yticks(range(len(cols))); ax.set_yticklabels(cols)
fig1.colorbar(im, label="corr_mine - corr_dutta")
fig1.tight_layout()
fig1.savefig(os.path.join(OUT, f"corr_diff_{tag}.png"), dpi=130)

# ---- histograms ----
k = int(np.ceil(len(cols) / 4))
fig2, axs = plt.subplots(k, 4, figsize=(16, 3 * k))
for axi, c in zip(axs.ravel(), cols):
    lo, hi = np.quantile(np.r_[m[c], d[c]], [0.005, 0.995])
    axi.hist(m[c], 100, range=(lo, hi), density=True, alpha=.5, label="mine")
    axi.hist(d[c], 100, range=(lo, hi), density=True, alpha=.5, label="dutta")
    axi.set_title(c, fontsize=9)
axs.ravel()[0].legend()
fig2.tight_layout()
fig2.savefig(os.path.join(OUT, f"hists_{tag}.png"), dpi=130)

print(f"\nsaved to {OUT}: stats_{tag}.csv, corr_diff_{tag}.png, hists_{tag}.png")
if show:
    plt.show()
else:
    print("no display available: open the PNGs, or ssh -X to see windows")
