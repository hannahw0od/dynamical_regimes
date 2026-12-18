#!/usr/bin/env python
"""
Build an El Nino / La Nina composite mean pentad cycle from the ERA5 yearly
pentad wind files.

- An ENSO event straddles the calendar year: it develops mid-year, peaks
  around Dec-Jan and decays the following spring.
- Each event year Y is the ONSET year. The event runs from --start-month in
  year Y to the month before it in year Y+1 (default July: Jul Y -> Jun Y+1).
- For each event, pentads start_pentad..73 are taken from year Y and pentads
  1..start_pentad-1 from year Y+1. Each pentad is then averaged over all events.
- The output is ordered as a normal Jan->Dec calendar (pentad 1..73), with the
  same variables, dims, coords, dtype and compression as
  era5_mean_pentad_cycle_2001-2024.nc, so it can be opened in its place.
  So pentad 1 is the mean of the Jan pentads of the Y+1 years and pentad 73 is
  the mean of the late-Dec pentads of the Y years.
- The start pentad is the first pentad whose synthetic date falls in the start
  month, using pd.date_range("2021-01-01", periods=73, freq="5D").
  For July this is pentad 38 (Jul 5-9), so pentad 37 (Jun 30 - Jul 4) comes
  from year Y+1.
- Optional --anomaly subtracts the all-years climatology.

Output dimensions:
    (pentad, level, latitude, longitude)

Suggested onset years for 2001-2024 (NOAA ONI based; CHECK AGAINST THE ONI TABLE
before using, these are not defaults):
    El Nino : 2002, 2004, 2006, 2009, 2014, 2015, 2018, 2023
    La Nina : 2005, 2007, 2008, 2010, 2011, 2016, 2017, 2020, 2021, 2022
    A 2024 onset cannot be used because 2025 is not in the data.

Examples:
    python make_enso_pentad_composite.py --phase elnino --years 2009 2015 2023
    python make_enso_pentad_composite.py --phase lanina --years 2010 2020 2021 --levels 850 200
    python make_enso_pentad_composite.py --phase elnino --years 2009 2015 --vars u v --anomaly

It can also be imported:
    from make_enso_pentad_composite import make_enso_composite
    ds = make_enso_composite([2009, 2015, 2023], phase="elnino")   # lazy dask Dataset
"""

import argparse
import os
import time

import numpy as np
import pandas as pd
import xarray as xr


# ============================================================
# 1. SETTINGS
# ============================================================

# Same folder as OUTPUT_DIR in pre_processing/era5_winds/get_era5_pentads.py
era_dir = "/home/users/hjwood/hwood/era5_pentads"

clim_file = os.path.join(era_dir, "era5_mean_pentad_cycle_2001-2024.nc")

FIRST_YEAR = 2001
LAST_YEAR = 2024
N_PENTADS = 73

VARIABLES = ["u", "v", "w"]


# ============================================================
# 2. HELPER FUNCTIONS
# ============================================================

def pentad_path(year, pentad):
    """Path of one pentad file (same naming as get_era5_pentads.py)."""
    return f"{era_dir}/{year}/era5_pentad_winds_{year}_p{pentad:02d}.nc"


def start_month_to_pentad(start_month):
    """First pentad (1..73) whose synthetic date falls in start_month."""
    synthetic_dates = pd.date_range("2021-01-01", periods=N_PENTADS, freq="5D")
    in_month = np.where(synthetic_dates.month == start_month)[0]
    return int(in_month[0]) + 1


def check_years(years, start_pentad):
    """Stop with a clear error if any event needs years outside the data."""
    if len(years) == 0:
        raise ValueError("Give at least one event year.")
    if len(set(years)) != len(years):
        raise ValueError(f"Duplicate event years: {years}")

    # With a January start, the event is entirely within year Y
    needs_next_year = start_pentad > 1
    last_allowed = LAST_YEAR - 1 if needs_next_year else LAST_YEAR

    bad = [y for y in years if y < FIRST_YEAR or y > last_allowed]
    if bad:
        raise ValueError(
            f"Event years {bad} are outside the usable range "
            f"{FIRST_YEAR}-{last_allowed}. Each onset year Y needs year Y"
            + (" and Y+1" if needs_next_year else "")
            + f" in the data ({FIRST_YEAR}-{LAST_YEAR})."
        )


def event_paths(year, start_pentad):
    """73 file paths for one event, in calendar (pentad 1..73) order.
    Pentads 1..start_pentad-1 come from year+1, the rest from year."""
    return [
        pentad_path(year + 1 if pentad < start_pentad else year, pentad)
        for pentad in range(1, N_PENTADS + 1)
    ]


# ============================================================
# 3. BUILD THE COMPOSITE (importable)
# ============================================================

def make_enso_composite(years, phase="enso", start_month=7, levels=None,
                        variables=None, anomaly=False):
    """Return the (lazy, dask-backed) composite mean pentad cycle.

    years       : list of ENSO onset years Y
    phase       : label stored in attrs, e.g. "elnino" / "lanina"
    start_month : first month of the event in year Y (1-12, default 7)
    levels      : pressure levels to keep (hPa), None = all
    variables   : variables to keep, None = u, v, w
    anomaly     : subtract the all-years climatology (clim_file)
    """

    years = sorted(int(y) for y in years)

    if not 1 <= start_month <= 12:
        raise ValueError(f"start_month must be 1-12, got {start_month}")

    start_pentad = start_month_to_pentad(start_month)
    check_years(years, start_pentad)

    variables = list(variables) if variables else list(VARIABLES)
    bad_vars = [v for v in variables if v not in VARIABLES]
    if bad_vars:
        raise ValueError(f"Unknown variables {bad_vars}; choose from {VARIABLES}")

    # --------------------------------------------------------
    # File list: one row per event, 73 pentads per row
    # --------------------------------------------------------

    paths = [event_paths(year, start_pentad) for year in years]

    missing = [p for row in paths for p in row if not os.path.exists(p)]
    if missing:
        raise FileNotFoundError(
            f"{len(missing)} pentad files missing, e.g.:\n  " + "\n  ".join(missing[:10])
        )

    # --------------------------------------------------------
    # Open lazily and average over events
    # --------------------------------------------------------

    def preprocess(ds):
        ds = ds[variables]
        if levels is not None:
            ds = ds.sel(level=list(levels))
        return ds

    all_events = xr.open_mfdataset(
        paths,
        combine="nested",
        concat_dim=["event", "pentad"],
        preprocess=preprocess,
    )

    composite = all_events.mean("event")

    # Every row is in calendar order, so pentad must be exactly 1..73
    if not np.array_equal(composite.pentad.values, np.arange(1, N_PENTADS + 1)):
        raise RuntimeError(f"Unexpected pentad coordinate: {composite.pentad.values}")

    # --------------------------------------------------------
    # Optional anomaly from the all-years climatology
    # --------------------------------------------------------

    if anomaly:
        clim = xr.open_dataset(clim_file, chunks={})[variables]
        if levels is not None:
            clim = clim.sel(level=list(levels))
        composite = composite - clim

    # --------------------------------------------------------
    # Metadata
    # --------------------------------------------------------

    year_offset = np.array(
        [1 if pentad < start_pentad else 0 for pentad in range(1, N_PENTADS + 1)],
        dtype="int32",
    )

    if start_pentad > 1:
        split_note = (
            f"pentads {start_pentad}-{N_PENTADS} are from onset year Y; "
            f"pentads 1-{start_pentad - 1} are from year Y+1"
        )
    else:
        split_note = f"pentads 1-{N_PENTADS} are all from onset year Y"

    composite.attrs = {
        "title": f"ERA5 {phase} composite mean pentad cycle",
        "enso_phase": phase,
        "event_years": np.array(years, dtype="int32"),
        "n_events": len(years),
        "start_month": int(start_month),
        "start_pentad": int(start_pentad),
        "pentad_year_split": split_note,
        "pentad_source_year_offset": year_offset,
        "pentad_source_year_offset_note": (
            "per pentad 1..73: 0 = taken from onset year Y, 1 = taken from Y+1"
        ),
        "event_spans": "; ".join(
            f"{y}-p{start_pentad:02d} to {y + 1 if start_pentad > 1 else y}-p"
            f"{start_pentad - 1 if start_pentad > 1 else N_PENTADS:02d}"
            for y in years
        ),
        "pentad_order": "calendar order Jan->Dec (pentad 1..73), same as the climatology",
        "anomaly": int(anomaly),
        "anomaly_reference": os.path.basename(clim_file) if anomaly else "none",
        "source": f"{era_dir}/<YEAR>/era5_pentad_winds_<YEAR>_pNN.nc",
        "created_by": "make_enso_pentad_composite.py",
    }

    return composite


# ============================================================
# 4. WRITE TO NETCDF
# ============================================================

def default_output_path(years, phase, levels=None, variables=None, anomaly=False):
    """e.g. era5_mean_pentad_cycle_elnino_2009-2015-2023.nc next to the climatology."""
    name = f"era5_mean_pentad_cycle_{phase}_{'-'.join(str(y) for y in sorted(years))}"
    if levels is not None:
        name += "_" + "-".join(str(lev) for lev in levels) + "hPa"
    if variables:
        name += "_" + "".join(variables)
    if anomaly:
        name += "_anom"
    return os.path.join(era_dir, name + ".nc")


def write_composite(composite, output_path, overwrite=False):
    """Write with the same compression as make_mean_pentad_cycle.py (zlib)."""
    if os.path.exists(output_path) and not overwrite:
        raise FileExistsError(f"{output_path} exists; use --overwrite to replace it")

    # Drop any encoding inherited from the input files so the netCDF library
    # picks the chunking, exactly as for the all-years climatology
    for name in composite.variables:
        composite[name].encoding = {}

    encoding = {name: {"zlib": True} for name in composite.data_vars}
    composite.to_netcdf(output_path, encoding=encoding)


# ============================================================
# 5. MAIN
# ============================================================

def main():

    parser = argparse.ArgumentParser(
        description="ENSO composite mean pentad cycle (calendar order) from ERA5 pentad winds."
    )
    parser.add_argument("--years", type=int, nargs="+", required=True,
                        help="ENSO onset years Y (event runs start-month Y to start-month-1 Y+1)")
    parser.add_argument("--phase", required=True,
                        help="label, e.g. elnino or lanina (used in filename and attrs)")
    parser.add_argument("--start-month", type=int, default=7,
                        help="first month of the event in year Y (default 7 = July)")
    parser.add_argument("--levels", type=int, nargs="+", default=None,
                        help="pressure levels to keep (hPa), default all")
    parser.add_argument("--vars", nargs="+", default=None, choices=VARIABLES,
                        help="variables to keep, default u v w")
    parser.add_argument("--anomaly", action="store_true",
                        help="subtract the all-years climatology")
    parser.add_argument("--out", default=None,
                        help="output file, or an existing directory to write the default name into")
    parser.add_argument("--overwrite", action="store_true",
                        help="replace the output file if it already exists")
    args = parser.parse_args()

    # --------------------------------------------------------
    # Output path
    # --------------------------------------------------------

    default_path = default_output_path(args.years, args.phase, args.levels, args.vars, args.anomaly)

    if args.out is None:
        output_path = default_path
    elif os.path.isdir(args.out):
        output_path = os.path.join(args.out, os.path.basename(default_path))
    else:
        output_path = args.out

    # --------------------------------------------------------
    # Build and write
    # --------------------------------------------------------

    start = time.time()

    composite = make_enso_composite(
        args.years,
        phase=args.phase,
        start_month=args.start_month,
        levels=args.levels,
        variables=args.vars,
        anomaly=args.anomaly,
    )

    print(f"Phase: {args.phase} | events: {composite.attrs['event_years'].tolist()}", flush=True)
    print(f"Start month {args.start_month} -> start pentad {composite.attrs['start_pentad']}: "
          f"{composite.attrs['pentad_year_split']}", flush=True)
    print(f"Variables: {list(composite.data_vars)} | levels: {composite.level.values.tolist()}", flush=True)
    print(f"Output size (uncompressed): {composite.nbytes / 1e9:.2f} GB", flush=True)
    print(f"Writing {output_path} ...", flush=True)

    write_composite(composite, output_path, overwrite=args.overwrite)

    print(f"wrote {output_path} | Time: {(time.time() - start) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
