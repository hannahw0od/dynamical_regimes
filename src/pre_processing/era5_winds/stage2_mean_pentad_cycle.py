#!/usr/bin/env python
"""
STAGE 2 of 4: Calculate the climatological pentad cycle.

For each of the 73 pentads, average that pentad over all the years.
Pentads are done one at a time (no dask), so progress is printed as it
goes and memory stays small: one pentad of all years is ~1.1 GB, and the
finished cycle is ~3.9 GB.

"""

import os
import time
import xarray as xr

START_YEAR = 2001
END_YEAR = 2021
OUTPUT_DIR = "/home/users/hjwood/hwood/era5_budget_pentads"

years = range(START_YEAR, END_YEAR + 1)


def pentad_path(year, p):
    return f"{OUTPUT_DIR}/{year}/era5_pentad_{year}_p{p:02d}.nc"


# Check for missing files before doing any work
missing = [
    pentad_path(year, p)
    for year in years
    for p in range(1, 74)
    if not os.path.isfile(pentad_path(year, p))
]

if missing:
    raise FileNotFoundError(
        f"{len(missing)} pentad files missing:\n"
        + "\n".join(missing[:10])
    )

# Average each pentad over the years, one pentad at a time
start = time.time()
pentad_means = []

for p in range(1, 74):
    year_data = []
    for year in years:
        with xr.open_dataset(pentad_path(year, p)) as ds:
            year_data.append(ds.load())

    stacked = xr.concat(year_data, dim="year", join="exact")
    pentad_means.append(stacked.mean("year", keep_attrs=True))

    elapsed = (time.time() - start) / 60
    print(f"Pentad {p:02d}/73 done ({elapsed:.1f} min)", flush=True)

# Combine the 73 pentads into one cycle
cycle = xr.concat(pentad_means, dim="pentad", join="exact")
cycle.attrs["description"] = (
    f"ERA5 mean pentad cycle, {START_YEAR}-{END_YEAR}; Feb 29 excluded"
)

# Save climatology
output = f"{OUTPUT_DIR}/era5_mean_pentad_cycle_{START_YEAR}-{END_YEAR}.nc"

cycle.to_netcdf(
    output,
    encoding={name: {"zlib": True} for name in cycle.data_vars}
)

print(f"Saved {output}", flush=True)
