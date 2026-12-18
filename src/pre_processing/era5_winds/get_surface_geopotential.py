#!/usr/bin/env python
"""
One-off: download ERA5 surface geopotential (orography x g), used to mask
pressure levels that lie below the ground (e.g. 850 hPa over Tibet).

It does not change with time, so a single hour is enough.
Writes SURFACE_GEOPOTENTIAL_FILE with z_surf (latitude, longitude), m^2/s^2.

Small and quick (one 2-D field), so it can be run on a login/sci node:
    module load jaspy
    python get_surface_geopotential.py
"""

import os

import xarray as xr

# Same 1 deg store as stage 1, so the orography is on the same grid as the winds
ERA5_URL = "gs://gcp-public-data-arco-era5/ar/1959-2022-1h-360x181_equiangular_with_poles_conservative.zarr"

OUTPUT_DIR = "/home/users/hjwood/hwood/era5_budget_pentads"
SURFACE_GEOPOTENTIAL_FILE = f"{OUTPUT_DIR}/era5_geopotential_at_surface.nc"


def main():
    ds = xr.open_zarr(ERA5_URL, chunks=None, storage_options={"token": "anon"}, consolidated=True)

    z_surf = ds["geopotential_at_surface"].load()
    z_surf = z_surf.rename("z_surf")
    z_surf.attrs["units"] = "m**2 s**-2"
    z_surf.attrs["long_name"] = "ERA5 geopotential at surface (orography x g)"

    os.makedirs(os.path.dirname(SURFACE_GEOPOTENTIAL_FILE), exist_ok=True)
    z_surf.to_netcdf(SURFACE_GEOPOTENTIAL_FILE)
    print(f"wrote {SURFACE_GEOPOTENTIAL_FILE}")


if __name__ == "__main__":
    main()
