#!/usr/bin/env python
"""
STAGE 1 OF 4: Download ERA5 hourly fields and calculate 5-day means.

Examples:
    python stage1_download_pentads.py --year 2020 --workers 8
    python stage1_download_pentads.py --year 2020 --workers 2 --pentads 1 2    (quick test)

"""

import argparse
import os
import threading
from concurrent.futures import ThreadPoolExecutor
import pandas as pd
import xarray as xr

# ERA5_URL = "gs://gcp-public-data-arco-era5/ar/full_37-1h-0p25deg-chunk-1.zarr-v3"
ERA5_URL = "gs://gcp-public-data-arco-era5/ar/1959-2022-1h-360x181_equiangular_with_poles_conservative.zarr"

# ERA5 name -> short name used in our files
FIELDS = {
    "u_component_of_wind": "u",
    "v_component_of_wind": "v",
    "vertical_velocity": "w",      # omega, Pa/s
    "geopotential": "z",           # m^2/s^2
}

# Products averaged hourly, for the eddy fluxes u'u', u'v', u'w' (= mean(ab) - mean(a) mean(b))
PRODUCTS = [
    ("u", "u"),
    ("u", "v"),
    ("u", "w"),
    # v-budget only:
    # ("v", "v"),
    # ("v", "w"),
]

# Pressure levels (hPa), high pressure to low pressure
LEVELS = [
    1000, 975, 950, 925, 900, 875, 850, 825, 800, 775,
    750, 700, 650, 600, 550, 500, 450, 400, 350, 300,
    250, 225, 200, 175, 150, 125, 100, 70, 50,
]

START_YEAR = 2001
END_YEAR = 2021          # inclusive

OUTPUT_DIR = "/home/users/hjwood/hwood/era5_budget_pentads"

def pentad_path(year, pentad):
    """Stage 1 output: one file per year and pentad (1 deg)."""
    return f"{OUTPUT_DIR}/{year}/era5_pentad_{year}_p{pentad:02d}.nc"


write_lock = threading.Lock()

UNITS = {
    "u": "m s**-1",
    "v": "m s**-1",
    "w": "Pa s**-1",
    "z": "m**2 s**-2",
}

def pentad_hours(year, pentad):
    """Return 120 hourly timestamps, excluding February 29."""

    hours = pd.date_range(
        f"{year}-01-01", f"{year + 1}-01-01",
        freq="h", inclusive="left"
    )

    hours = hours[~((hours.month == 2) & (hours.day == 29))]

    start = (pentad - 1) * 120
    return hours[start:start + 120]

def process_pentad(pentad, year, era5):

    filename = pentad_path(year, pentad)

    if os.path.exists(filename):
        print(f"Skipping pentad {pentad}: already exists")
        return

    hours = pentad_hours(year, pentad)
    total = None

    # The 1 deg store saves 8 hours per chunk, so load a whole day (3 chunks) at a time
    for day_start in hours[::24]:

        # Load the 24 hourly fields for this day
        day_end = day_start + pd.Timedelta(hours=23)
        data = era5.sel(time=slice(day_start, day_end)).load().astype("float64")

        # Stop if any hours are missing (e.g. a year after 2021, where the 1 deg store ends)
        if data.sizes["time"] != 24:
            raise ValueError(f"expected 24 hours from {day_start}, got {data.sizes['time']}")

        # Calculate hourly products (each hour times the same hour)
        for a, b in PRODUCTS:
            data[a + b] = data[a] * data[b]

        # Add up the 24 hours, then add the day to the running total
        day_sum = data.sum("time")

        if total is None:
            total = day_sum
        else:
            total += day_sum

    # Calculate pentad means
    mean = (total / len(hours)).astype("float32")
    mean = mean.expand_dims(pentad=[pentad])

    # Add metadata
    for name, units in UNITS.items():
        if name in mean:
            mean[name].attrs["units"] = units

    for a, b in PRODUCTS:
        mean[a + b].attrs["units"] = f"({UNITS[a]}) ({UNITS[b]})"
        mean[a + b].attrs["long_name"] = f"Pentad mean of hourly {a}*{b}"

    mean.attrs["description"] = (
        f"ERA5 pentad {pentad}, {year}; Feb 29 excluded"
    )

    mean = mean.transpose("pentad", "level", "latitude", "longitude").isel(latitude=slice(None, None, -1))

    # Save safely
    os.makedirs(os.path.dirname(filename), exist_ok=True)

    with write_lock:
        temporary = filename + ".tmp"
        mean.to_netcdf(
            temporary,
            encoding={name: {"zlib": True} for name in mean.data_vars}
        )
        os.replace(temporary, filename)

    print(f"Saved pentad {pentad}/73", flush=True)


def main():

    parser = argparse.ArgumentParser()
    parser.add_argument("--year", type=int, required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--pentads", type=int, nargs="+",
                        choices=range(1, 74),
                        default=list(range(1, 74)))
    args = parser.parse_args()

    era5 = xr.open_zarr(
        ERA5_URL,
        chunks=None,
        storage_options={"token": "anon"},
        consolidated=True,
    )

    era5 = era5[list(FIELDS)].sel(level=LEVELS).rename(FIELDS)

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(
            lambda p: process_pentad(p, args.year, era5),
            args.pentads
        ))


if __name__ == "__main__":
    main()
