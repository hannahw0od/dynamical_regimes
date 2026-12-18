#!/usr/bin/env python
"""
Coarsen the 1 degree budget and export one CSV per level

For each pressure level it writes, in CSV_DIR:

  era5_pentad_{COARSEN}deg_ageo_dataframe_<level>hPa.csv
      The 14 columns used for the full-budget clustering, in the same order as
      the Dutta et al. reference CSV: 60S-60N, rows flattened in
      (pentad, lat, lon) order, ageostrophic = fvR + dphidx.
      73 x 41 x 120 = 359,160 rows.

A box is kept only if all its 1 degree cells are above ground  and a ..._kept_rows.npy file 
(True/False for each of the grid rows) records which rows those are, 
so cluster labels can be put back on the map.

Examples:
    python coarsen_and_csv.py                       all levels
    python coarsen_and_csv.py --levels 850 500 200
"""

import argparse
import os

import numpy as np
import pandas as pd
import xarray as xr

OUTPUT_DIR = "/home/users/hjwood/hwood/era5_budget_pentads"
BUDGET_1DEG_FILE = f"{OUTPUT_DIR}/era5_mom_budget_1deg_2001-2021.nc"     # from stage 3
CSV_DIR = f"{OUTPUT_DIR}/csv_coarse"

COARSEN = 3 # box size in 1 degree cells (3 -> 3 deg)
LAT_LIMIT = 60.0      # CSV covers LAT_LIMIT S to LAT_LIMIT N, like the reference

# Column order of the Dutta et al. clustering CSV
CSV_COLUMNS = [
    "dudt", "fvD", "eddies",
    "uD_duDdx", "uD_duRdx", "uR_duDdx", "uR_duRdx",
    "vD_duDdy", "vD_duRdy", "vR_duDdy", "vR_duRdy",
    "w_duDdp", "w_duRdp", "ageostrophic",
]

def main():

    # If levels is specified in sbatch, obtain them from the command-line arguments
    parser = argparse.ArgumentParser()
    parser.add_argument("--levels", type=int, nargs="+")
    args = parser.parse_args()

    # Open pbudget dataset and select the latitude range of interest
    budget = xr.open_dataset(BUDGET_1DEG_FILE)

    # The stage 3 latitudes carry float noise (e.g. 60.00000000000001), which would make the
    # slice below silently drop the +-60 rows; round them to clean 1 deg values first
    budget = budget.assign_coords(lat=budget.lat.round(3))

    # Add an extra half-box at each edge so boxes are centred from -LAT_LIMIT to LAT_LIMIT
    # e.g. -60, -57, ..., 57, 60
    half = (COARSEN-1) / 2
    budget = budget.sortby("lat").sel(lat=slice(-LAT_LIMIT - half, LAT_LIMIT + half))

    # Determine which pressure levels to process
    # Default is all levels if --levels isn't specified
    levels = args.levels or [int(level) for level in budget.level.values]

    # Create the CSV output directory
    os.makedirs(CSV_DIR, exist_ok=True)

    # Loop over each pressure level and convert the data to CSV
    for level in levels:

        band = budget.sel(level=level).load()

        # Build the ageostrophic term first (on 1 deg grid) so its coarsened like the other terms
        band["ageostrophic"] = band["fvR"] + band["dphidx"]

        # Select the fields needed for the CSV
        fields = band[CSV_COLUMNS]

        # Determine which grid points have complete data for all CSV columns
        # If any grid point has missing data for any CSV column, it will be marked as False in 'ok'
        # If False set to zero in the weight array
        ok = fields.to_array().notnull().all(dim="variable")
        weight = np.cos(np.deg2rad(band.lat)) * ok

        # Area-weighted box
        # Any boxes with nans (any unweighted missing data) 
        # should be excluded from the area-weighted calculation
        block = dict(lat=COARSEN, lon=COARSEN) # Define the size of the coarsening block for lat and lon

        # Perform the area-weighted coarsening for each variable in the fields dataset
        coarse = (fields.fillna(0) * weight).coarsen(block).sum() / weight.coarsen(block).sum()

        # Mask out coarse boxes that contain any missing data in the original fine grid
        coarse = coarse.where(ok.coarsen(block).all())

        # Ensure the coarse data has the correct dimension order for further processing
        coarse = coarse.transpose("pentad", "lat", "lon")

        # Create a DataFrame with all columns
        table = pd.DataFrame({name: coarse[name].values.ravel() for name in CSV_COLUMNS})

        csv_path = f"{CSV_DIR}/era5_pentad_{COARSEN}deg_{level}hPa.csv"

        # Determine which rows have complete data (no NaNs)
        complete = table.notna().all(axis=1).values

        # If all rows have complete data, write the entire table to CSV
        if complete.all():
            table.to_csv(csv_path, index=False)
            print(f"wrote {csv_path} ({len(table)} rows)")

        # Otherwise, write only the rows with complete data and save the indices of kept rows
        else:
            table[complete].to_csv(csv_path, index=False)
            rows_path = csv_path.replace(".csv", "_kept_rows.npy")
            np.save(rows_path, complete)
            print(f"wrote {csv_path} ({complete.sum()} of {len(table)} rows; "
                  f"{(~complete).sum()} below-ground rows dropped, see {os.path.basename(rows_path)})")


if __name__ == "__main__":
    main()