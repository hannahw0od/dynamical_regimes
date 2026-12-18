"""
- Calculate divergent and rotational winds and velocity potential at 200 hPa.
- Use ERA5 mean pentad winds (2001–2024) & Helmholtz decompose each pentad.
- Decomposition is performed globally because the spectral calculations require full-globe data 

Output variables:
    u_div, v_div : Divergent wind components (m/s)
    u_rot, v_rot : Rotational wind components (m/s)
    chi          : Velocity potential (m^2/s)

Output dimensions:
    (pentad, level, latitude, longitude)
"""

import os
import gc
import time

import numpy as np
import xarray as xr
from skyborn.windspharm.standard import VectorWind


# ============================================================
# 1. FILE PATHS
# ============================================================

era_dir = "/home/users/hjwood/hwood/era5_pentads/"

era_file = os.path.join(
    era_dir,
    "era5_mean_pentad_cycle_2001-2024.nc"
)

divrot_file = os.path.join(
    era_dir,
    "era5_divrotchi200hPa_mean_pentad_cycle_2001-2024.nc"
)


# ============================================================
# 2. MAIN PROCESSING
# ============================================================

def main():

    # --------------------------------------------------------
    # Load global ERA5 winds at 200 hPa
    # --------------------------------------------------------

    era_ds = xr.open_dataset(era_file)

    winds = era_ds[["u", "v"]].sel(level=200).load()

    # Store results for each pentad
    variables = ["u_div", "v_div", "u_rot", "v_rot", "chi"]
    results = {var: [] for var in variables}

    # --------------------------------------------------------
    # Helmholtz decomposition for each pentad
    # --------------------------------------------------------

    total_start = time.time()

    for i, pentad in enumerate(winds.pentad.values):
        pentad_start = time.time()

        # Select winds for the current pentad
        wind_pentad = winds.sel(pentad=pentad)

        # Initialise vector wind object
        vw = VectorWind(
            wind_pentad["u"],
            wind_pentad["v"]
        )

        # Calculate divergent and rotational components
        u_div, v_div, u_rot, v_rot = vw.helmholtz()

        # Calculate velocity potential (chi)
        _, chi = vw.sfvp()

        # Store results as float32 to reduce memory usage
        components = [u_div, v_div, u_rot, v_rot, chi]

        for var, component in zip(variables, components):
            results[var].append(
                np.asarray(component, dtype="float32")
            )

        # Free memory after each pentad
        del vw, u_div, v_div, u_rot, v_rot, chi
        gc.collect()

        # Time taken for this pentad
        elapsed = time.time() - pentad_start
    
        # Estimate remaining time
        total_elapsed = time.time() - total_start
        remaining = (
            total_elapsed / (i + 1)
        ) * (len(winds.pentad) - i - 1)
    
        print(
            f"Pentad {i + 1}/{len(winds.pentad)} | "
            f"Time: {elapsed:.1f}s | "
            f"Remaining: {remaining / 60:.1f} min",
            flush=True
        )

    # --------------------------------------------------------
    # Combine results into an xarray Dataset
    # --------------------------------------------------------

    dims = ("pentad", "latitude", "longitude")

    divrot_ds = xr.Dataset(
        data_vars={
            var: (dims, np.stack(results[var]))
            for var in variables
        },
        coords={
            "pentad": winds.pentad,
            "latitude": winds.latitude,
            "longitude": winds.longitude
        }
    )

    # --------------------------------------------------------
    # Set units
    # --------------------------------------------------------

    # Velocity potential units of m^2/s
    divrot_ds["chi"].attrs["units"] = "m^2/s"

    # Wind components in m/s
    for var in ["u_div", "v_div", "u_rot", "v_rot"]:
        divrot_ds[var].attrs["units"] = "m/s"

    # Retain pressure level dimension for compatibility
    # with the seasonal evolution analysis notebook
    divrot_ds = divrot_ds.expand_dims(
        level=[200],
        axis=1
    )

    # --------------------------------------------------------
    # Save output
    # --------------------------------------------------------

    print(divrot_ds)

    divrot_ds.to_netcdf(divrot_file)

    print(f"Saved: {divrot_file}")


# ============================================================
# 3. RUN SCRIPT
# ============================================================

if __name__ == "__main__":
    main()