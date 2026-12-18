import os
import glob
import sys
import xarray as xr

''' Calculate the average daily rainfall across years
2001 - 2024 from rainfall monthly mean data '''

output_dir = "/home/users/hjwood/hwood/imerg/pentads_nofeb29"
os.makedirs(output_dir, exist_ok=True)
out_name = "av_mean_pentad_rainfall.nc"

path = "/home/users/hjwood/hwood/imerg/pentads_nofeb29"
pattern = "*pentad_mean_rainfall_*"

files = glob.glob(os.path.join(path, pattern))

ds = xr.open_mfdataset(
    files,
    engine="h5netcdf",
    chunks={"pentad": 73},
    combine="by_coords",
    parallel=True,
)

pentad = ds.mean("year")
pentad.to_netcdf(os.path.join(output_dir, out_name))
print(f"Wrote {pentad}")