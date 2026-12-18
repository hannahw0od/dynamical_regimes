import os
import glob
import sys
import calendar
import xarray as xr

year = int(sys.argv[1])
print(f"Processing year: {year}")

output_dir = "/home/users/hjwood/hwood/imerg/pentads_nofeb29"
os.makedirs(output_dir, exist_ok=True)

base = "/badc/gpm/data/GPM-IMERG-v7/"
year_path = os.path.join(base, str(year))

def collect_files(days):
    files = []
    for doy in days:
        day_path = os.path.join(year_path, f"{doy:03d}")
        if os.path.exists(day_path):
            files.extend(glob.glob(os.path.join(day_path, "*.HDF5")))
    return sorted(files)

FILES_PER_DAY = 48  # IMERG is half-hourly: 48 files in a complete day


def days_in_pentad(pentad):
    """Day-of-year numbers (in this year) of the 5 days of a pentad. Feb 29 is skipped."""
    start_doy = (pentad - 1) * 5 + 1
    days = list(range(start_doy, start_doy + 5))

    if calendar.isleap(year):
        days = [day + 1 if day >= 60 else day for day in days]
    return days


# Check every pentad has all its files BEFORE doing any work. A missing file
# would silently lower the mean, so stop instead and say what is missing.
incomplete = []
for pentad in range(1, 74):
    days = days_in_pentad(pentad)
    n_found = len(collect_files(days))
    n_expected = FILES_PER_DAY * len(days)
    if n_found != n_expected:
        incomplete.append(f"pentad {pentad} (DOY {days[0]}-{days[-1]}): found {n_found} files, expected {n_expected}")

if incomplete:
    sys.exit(f"ERROR: IMERG data for {year} is incomplete, nothing was written:\n" + "\n".join(incomplete))


pentad_outputs = []

for pentad in range(1, 74):

    days = days_in_pentad(pentad)
    files = collect_files(days)

    print(
        f"Pentad {pentad}: "
        f"DOY {days[0]}-{days[-1]}, "
        f"found {len(files)} files"
    )

    pentad_total = None


    for f in files:
        with xr.open_dataset(
            f,
            engine="h5netcdf",
            group="Grid",
            chunks=None,
        ) as ds:
            daily_total = ds["precipitation"].sum(dim="time", skipna=True).load() / 2

            if pentad_total is None:
                pentad_total = xr.zeros_like(daily_total)

            pentad_total = pentad_total + daily_total

    # Average daily rainfall within the pentad
    n_days = len(days)
    pentad_mean = pentad_total / n_days
    
    pentad_mean = pentad_mean.expand_dims(
        pentad=[pentad],
        year=[year]
    )
    
    pentad_outputs.append(pentad_mean)

    # This is for cumulative precipitation
    # pentad_total = pentad_total.expand_dims(pentad=[pentad], year=[year])
    # pentad_outputs.append(pentad_total)

ds_year = xr.concat(pentad_outputs, dim="pentad")
out = os.path.join(output_dir, f"pentad_mean_rainfall_{year}.nc")
ds_year.to_netcdf(out)

print(f"Wrote {out}")