# ERA5 zonal momentum budget pipeline

Zonal (u) momentum budget of the ERA5 mean pentad cycle (2001-2021, 29 levels
1000-50 hPa), in the same layout as the Dutta et al. reference
(14-column clustering CSV), but kept on the 1 deg grid rather than regridded to T42.

## Run order

Submit from this folder with `module load jaspy` loaded. Logs go to `slurm_dump/`
and outputs to `~/hwood/era5_budget_pentads/`. 

| # | Command | What it does | Output |
|---|---|---|---|
| 0 | `python get_surface_geopotential.py` | orography for the below-ground mask (one-off) | `era5_geopotential_at_surface.nc` |
| 1 | `sbatch run_stage1_download.sh` (one year: `--array=2020`) | hourly u, v, w, z, uu, uv, uw -> 73 pentad means per year | `<year>/era5_pentad_<year>_pNN.nc` |
| 2 | `sbatch run_stage2_mean_cycle.sh` | mean over years | `era5_mean_pentad_cycle_2001-2021.nc` |
| 3 | `sbatch run_stage3_budget.sh` | eddy fluxes, Helmholtz, budget terms, mask | `era5_mom_budget_1deg_2001-2021.nc` |
| 4 | `sbatch run_stage4_csv.sh` (some levels: `--export=ALL,LEVELS="850 500 200"`) | clustering CSV per level, at 1 deg | `csv/era5_pentad_1deg_ageo_dataframe_<L>hPa.csv` |

To test stage 1 quickly (two pentads, interactively), run
`python stage1_download_pentads.py --year 2020 --workers 2 --pentads 1 2`.

Each script has its settings (years, levels, paths) at the top. 

## Method

* **Source:** the ARCO ERA5 hourly 1 deg store
  (`gs://gcp-public-data-arco-era5/ar/1959-2022-1h-360x181_equiangular_with_poles_conservative.zarr`).
  It ends on 2021-12-31, which is why the pipeline stops at 2021.
* **Eddies:** Eddy fluxes are `u'a' = mean(ua) - mean(u) mean(a)`. `ua` is computed on hourly 
timesteps when downloading `u` and `a` to obtain pentad averages `mean(ua)`, `mean(u)`, and `mean(a)`.
These pentad averages are used to obtain the pentad averaged `u'a'`. It is not required to compute `u'a'` 
on hourly timesteps as 
  $$
  [u'a'] = [(u - [u])(a - [a])] = [ua] - [u][a]
  $$
Eddies capture both sub-pentad transients and yearly variability.
* **Gradient Means:** Gradients are taken only on the means instead of computing hourly
(The derivative of the mean is equal to the mean of the derivatives of the individual terms):
$$
\frac{d}{dx}\langle y \rangle
= \left\langle \frac{dy}{dx} \right\rangle
$$
* **Pentads:** 365-day calendar with Feb 29 dropped. Pentad 12 is Feb 25 - Mar 1.
* **Below ground:** points where the level, or the level below it, is underground
  are NaN. Where that leaves gaps in 60S-60N, the CSV keeps only complete rows,
  and `..._kept_rows.npy` (one True/False per row of the 3,179,880) records which
  rows were kept.
* **Storage:** about 2.8 GB per year from stage 1, or about 60 GB in total.
* **v-budget:** uncomment `vv` and `vw` in `PRODUCTS` in stage 1. Stage 3 only
  computes the u-budget so far.

## Budget terms (m/s/day, right-hand-side tendencies)

The vertical coordinate is pressure p, so the vertical velocity is omega (`w`) and
`z` is geopotential.

| Name | Term |
|---|---|
| `dudt` | du/dt (centred difference between pentad neighbours) |
| `fvD`, `fvR` | f v, with v divergent / rotational |
| `dphidx` | -dz/dx |
| `uX_duYdx` | -uX duY/dx, where X and Y are D or R |
| `vX_duYdy` | -vX duY/dy, where X and Y are D or R|
| `w_duYdp` | -omega duY/dp, where Y is D or R |
| `eddies` | -d(u'u')/dx - d(u'v')/dy - d(u'w')/dp |
| `metric` | u v tan(lat)/a (not in the reference) |
| `residual` | sum of all the terms above (including metric) - dudt |

The CSV has the reference's 14 columns: `dudt, fvD, eddies, uD_duDdx, uD_duRdx,
uR_duDdx, uR_duRdx, vD_duDdy, vD_duRdy, vR_duDdy, vR_duRdy, w_duDdp, w_duRdp,
ageostrophic`, where `ageostrophic = fvR + dphidx`. It covers 60S-60N at 1 deg,
with rows in (pentad, lat, lon) order: 73 x 121 x 360 = 3,179,880 rows, against
411,136 for the reference on T42.

## Differences from Dutta et al.

| | Reference | This pipeline |
|---|---|---|
| Data | 3-hourly, 1 deg, 1979-2023 | hourly, 1 deg, 2001-2021 |
| Output grid | T42 (128 x 64) | 1 deg (360 x 181) |
| Order | daily climatology -> budget -> pentads | pentad climatology -> budget |
| Metric term | not included | separate `metric` variable |
