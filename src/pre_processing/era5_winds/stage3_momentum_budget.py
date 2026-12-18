#!/usr/bin/env python
"""
STAGE 3 of 4: the zonal momentum budget of the mean pentad cycle, on a 1 deg grid.

Steps
  1. Eddy fluxes: u'a' = mean(ua) - mean(u) mean(a)   for a = u, v, w.
  2. Helmholtz decomposition of the mean (u, v) on every level and pentad:
     divergent (D) and rotational (R) parts.
  3. Every term of the u-budget, written as a tendency on the right-hand side,
     so a positive term accelerates the flow eastward. Names match
     era5_mom_budget_200hPa_isca_grid.nc (Dutta et al.):

     with a = Earth radius, p = pressure, omega = vertical velocity in pressure coords, z = geopotential:

        dudt                            du/dt (centred difference between pentad neighbours)
        fvD, fvR                        + f v
        dphidx                          - dz/dx
        uX_duYdx  (X, Y = D or R)       - uX duY/dx
        vX_duYdy                        - vX duY/dy
        w_duYdp                         - omega duY/dp
        eddies                          - d(u'u')/dx - d(u'v')/dy - d(u'w')/dp
        metric                          + u v tan(lat) / a     (NOT in the reference file)
        residual                        sum of all the terms above - dudt


     All terms are in m/s/day. (Convert m/s^2 to m/s/day by multiplying with SECONDS_PER_DAY,
     to align with Dutta et al.)
  4. Mask points below the ground, and points whose level below is underground
     (their d/dp would use extrapolated ERA5 values).

Output: BUDGET_1DEG_FILE with the terms, the 1 deg mean winds
(u_div, v_div, u_rot, v_rot) and the mask "valid",
on (pentad, level, lat, lon), lat ascending.

Needs SURFACE_GEOPOTENTIAL_FILE (run get_surface_geopotential.py once).

Note that warnings "invalid value encountered in divide" may appear 
as dx=0 at the poles

"""

import time

import numpy as np
import xarray as xr

import metpy.calc as mpcalc

from windspharm.standard import VectorWind

START_YEAR = 2001
END_YEAR = 2021

OUTPUT_DIR = "/home/users/hjwood/hwood/era5_budget_pentads"
CLIMATOLOGY_FILE = f"{OUTPUT_DIR}/era5_mean_pentad_cycle_{START_YEAR}-{END_YEAR}.nc"    # from stage 2
SURFACE_GEOPOTENTIAL_FILE = f"{OUTPUT_DIR}/era5_geopotential_at_surface.nc"
BUDGET_1DEG_FILE = f"{OUTPUT_DIR}/era5_mom_budget_1deg_{START_YEAR}-{END_YEAR}.nc"

A = 6.371e6                 # Earth radius, m
OMEGA = 7.2921e-5           # s^-1
SECONDS_PER_DAY = 86400.0

# --------------------------------------------------
# Main
# --------------------------------------------------

def main():
    # ---- 1. Load and prepare dataset --------------------------
    started = time.time()

    # Load the climatology dataset for the specified period
    clim = xr.open_dataset(CLIMATOLOGY_FILE)

    # Levels from high to low pressure, so "the level below" is index k-1
    clim = clim.sortby("level", ascending=False)
    levels = clim.level.values
    p_pa = levels.astype("float64") * 100.0 # convert hPa to Pa

    # Stop if latitudes are not in expected order
    if clim.latitude.values[0] < clim.latitude.values[-1]:
        raise ValueError("expected ERA5 latitudes running 90 -> -90")

    # Check that all required variables are present in the dataset
    names = list(clim.data_vars)
    for needed in ["u", "v", "w", "z", "uu", "uv", "uw"]:
        if needed not in names:
            raise KeyError(f"{needed} missing from {CLIMATOLOGY_FILE}")

    # Load the latitude and longitude arrays to get dx and dy
    lat = clim.latitude.values
    lon = clim.longitude.values
    dx, dy = mpcalc.lat_lon_grid_deltas(lon, lat)

    # Add .magnitude to get the raw values 
    # Before dx and dy were quantities with units, now they are raw float values in meters
    dx = dx.magnitude
    dy = dy.magnitude

    # dx and dy needs to have a 3rd (pressure level) dimension
    # This is because MetPy calculations expect grid spacing to have the same number of dims as wind fields
    # The extra dimension ensures broadcasting over pressure levels
    dx = dx[np.newaxis, :, :]
    dy = dy[np.newaxis, :, :]

    # ---- 2. eddy fluxes (in place, to save memory) --------------------------
    # Compute eddy fluxes by removing the mean flow contribution
    # [u'v'] = [uv] - [u][v]
    # For each [uv] value, subtract the product of the mean flows [u][v] to get the eddy flux

    # Note: convert to numpy arrays from xarray DataArrays for numpy operations later in the script
    u = clim["u"].values
    v = clim["v"].values
    w = clim["w"].values
    z = clim["z"].values

    upup = clim["uu"].values
    upup -= u * u

    upvp = clim["uv"].values
    upvp -= u * v

    upwp = clim["uw"].values
    upwp -= u * w

    # ---- 3 & 4. Helmholtz and budget terms, pentad by pentad -----------------------
    # Array of momentum budget terms
    term_names = [
        "fvD", "fvR", "dphidx", "metric", "eddies",
        "uD_duDdx", "uD_duRdx", "uR_duDdx", "uR_duRdx",
        "vD_duDdy", "vD_duRdy", "vR_duDdy", "vR_duRdy",
        "w_duDdp", "w_duRdp",
    ]

    # Get the shape of the input data (number of pentads, levels, latitudes, longitudes)
    npent, nlev, nlat, nlon = u.shape

    # Get the Coriolis parameter for each latitude
    f = 2 * OMEGA * np.sin(np.deg2rad(lat))  # (nlat,)

    # Create arrays to hold the momentum budget terms and Helmholtz decomposedwinds
    terms = {name: np.empty((npent, nlev, nlat, nlon), dtype="float32") for name in term_names}
    winds = {name: np.empty((npent, nlev, nlat, nlon), dtype="float32")
             for name in ["u_div", "v_div", "u_rot", "v_rot"]}

    print("Helmholtz decomposition and budget terms ...", flush=True)

    # Loop over each pentad to compute the Helmholtz decomposition and budget terms
    for i in range(npent):
        ui, vi, wi, zi = u[i], v[i], w[i], z[i]                  # (level, lat, lon)

        # windspharm wants (lat, lon, n) with latitude north -> south

        # Move axis from (level, lat, lon) to (lat, lon, level) for VectorWind
        vw = VectorWind(np.moveaxis(ui, 0, -1), np.moveaxis(vi, 0, -1),
                        gridtype="regular")

        # Move axis back from (lat, lon, level) to (level, lat, lon) after Helmholtz decomposition
        uD, vD, uR, vR = (np.moveaxis(x, -1, 0) for x in vw.helmholtz())

        # Compute spatial derivatives of the Helmholtz decomposed winds

        # uD has dims (level, lat, lon)
        # Add .m to get the magnitude of the derivative as a numpy array (ignoring units)
        dx_uD = mpcalc.first_derivative(uD, delta=dx, axis=-1).m
        dx_uR = mpcalc.first_derivative(uR, delta=dx, axis=-1).m
        dy_uD = mpcalc.first_derivative(uD, delta=dy, axis=-2).m
        dy_uR = mpcalc.first_derivative(uR, delta=dy, axis=-2).m
        # uneven spacing in pressure levels so use x instead of delta
        dp_uD = mpcalc.first_derivative(uD, x=p_pa, axis=0).m
        dp_uR = mpcalc.first_derivative(uR, x=p_pa, axis=0).m

        # Compute derivative of geopotential
        dx_phi = mpcalc.first_derivative(zi, delta=dx, axis=-1).m

        # Compute spatial derivatives of eddies
        dx_upup = mpcalc.first_derivative(upup[i], delta=dx, axis=-1).m
        dy_upvp = mpcalc.first_derivative(upvp[i], delta=dy, axis=-2).m
        dp_upwp = mpcalc.first_derivative(upwp[i], x=p_pa, axis=0).m

        # Combine all the computed terms into a dictionary for this pentad
        # Note: f has shape (nlat,), so we need to add a new axis to match the shape of vD and vR (level, lat, lon)
        new = {
            "fvD": f[:, None] * vD,
            "fvR": f[:, None] * vR,
            "dphidx": -dx_phi,
            "metric": ui * vi * np.tan(np.deg2rad(lat))[:, None] / A,
            "eddies": (-dx_upup
                       - dy_upvp
                       - dp_upwp),
            "uD_duDdx": -uD * dx_uD, "uD_duRdx": -uD * dx_uR,
            "uR_duDdx": -uR * dx_uD, "uR_duRdx": -uR * dx_uR,
            "vD_duDdy": -vD * dy_uD, "vD_duRdy": -vD * dy_uR,
            "vR_duDdy": -vR * dy_uD, "vR_duRdy": -vR * dy_uR,
            "w_duDdp": -wi * dp_uD, "w_duRdp": -wi * dp_uR,
        }

        # Store computed terms as m/s/day
        for name, value in new.items():
            terms[name][i] = value * SECONDS_PER_DAY

        # Store Helmholtz decomposed winds for this pentad
        for name, value in zip(["u_div", "v_div", "u_rot", "v_rot"], [uD, vD, uR, vR]):
            winds[name][i] = value

    print(f"  done ({(time.time() - started) / 60:.1f} min)", flush=True)

    # Time tendencies: centred difference over neighbouring pentads, cyclic
    def ddt(x):

        # Compute du as 
        du = (np.roll(x, -1, axis=0) - np.roll(x, 1, axis=0))

        # Compute dt as the time difference between neighbouring pentads
        dt = 5 * SECONDS_PER_DAY

        # Compute centred difference as du/2dt and convert to m/s/day
        dx_u = du / (2 * dt) * SECONDS_PER_DAY

        return dx_u

    # Compute time tendency
    terms["dudt"] = ddt(u)
    terms["duDdt"] = ddt(winds["u_div"])
    terms["duRdt"] = ddt(winds["u_rot"])

    # Define the right-hand-side terms of the momentum budget
    rhs = ["fvD", "fvR", "metric", "dphidx", "eddies",
           "uD_duDdx", "uD_duRdx", "uR_duDdx", "uR_duRdx",
           "vD_duDdy", "vD_duRdy", "vR_duDdy", "vR_duRdy",
           "w_duDdp", "w_duRdp"]

    # Start the residual as the negative of the time tendency
    residual = -terms["dudt"]

    # Add each right-hand-side term to the residual
    for name in rhs:
        residual += terms[name]

    # Store the final residual in the terms dictionary
    terms["residual"] = residual

    # Delete the residual variable to free memory
    del residual

    # ---- 5 apply below-ground mask ----------------------------------------
    z_surf = xr.open_dataset(SURFACE_GEOPOTENTIAL_FILE)["z_surf"]

    # Stored as (lon,lat) so change to (lat,lon)
    z_surf = z_surf.sortby("latitude", ascending=False).transpose("latitude", "longitude").values

    # Create a mask for levels above the surface
    above = z >= z_surf                       # (pentad, level, lat, lon)
    valid = above.copy()

    # Check the current level is above ground and that the level below is also valid
    # This ensures derivative calculations do not include below-ground levels
    valid[:, 1:] &= above[:, :-1]

    # Apply the mask to all terms, setting below-ground values to NaN
    for name in terms:
        terms[name][~valid] = np.nan

    # ---- output ------------------------------------------------------------------
    dims = ("pentad", "level", "lat", "lon")
    coords = {"pentad": clim.pentad.values, "level": levels, "lat": lat, "lon": lon}

    # Define the data dictionary for the output dataset
    # For each name in terms, create an entry with dimensions set above and an array with the data
    data = {name: (dims, terms[name]) for name in terms}

    # Add the winds data to the output dataset as well
    data.update({name: (dims, winds[name]) for name in winds})

    # Add the validity mask to the output dataset as well
    data["valid"] = (dims, valid)

    # Create the xarray Dataset with the data and coordinates
    ds = xr.Dataset(data, coords=coords)

    # Set units and descriptions for the terms
    for name in terms:
        ds[name].attrs["units"] = "m s**-1 day**-1"
    ds["valid"].attrs["description"] = "1 where the level and the level below it are above the ground"
    ds["eddies"].attrs["description"] = "-d(u'u')/dx - d(u'v')/dy - d(u'w')/dp"
    ds["metric"].attrs["description"] = "u v tan(lat) / a; not in the Dutta et al. reference file"
    ds["residual"].attrs["description"] = "sum of right-hand-side terms (incl. metric) - dudt"
    ds["level"].attrs["units"] = "hPa"
    ds.attrs["description"] = f"Zonal momentum budget of the ERA5 mean pentad cycle"

    ds = ds.sortby("lat")      # ascending, like the reference

    # Define the encoding for the output NetCDF file, using chunking by pentad and level
    encoding = {name: {"chunksizes": (1, 1, nlat, nlon)} for name in ds.data_vars}

    ds.to_netcdf(BUDGET_1DEG_FILE, encoding=encoding)

    print(f"wrote {BUDGET_1DEG_FILE} ({(time.time() - started) / 60:.1f} min)")


if __name__ == "__main__":
    main()
