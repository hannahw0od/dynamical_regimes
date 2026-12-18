import xarray as xr
import os
import glob
import numpy as np
import math
import pandas as pd

from scipy.ndimage import label, generate_binary_structure
from scipy.ndimage import gaussian_filter

import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from matplotlib.colors import ListedColormap
import matplotlib.ticker as mticker
from global_land_mask import globe

# Helper function to regrid 
def regrid_func(ds, desired_ds):
    '''
    ds - file you want to be re-gridded
    desired_ds - file with the grid you want to get to
    ''' 

    ds_regrid = ds.sel(
        lon=desired_ds.lon,
        lat=desired_ds.lat,
        method='nearest',
    ).assign_coords(lon=desired_ds.lon, lat=desired_ds.lat)

    # Note assign_coords restores cluster coordinates, preventing duplicate indices from nearest-neighbours

    return ds_regrid

# Helper function to select a subregion of the dataset
def crop_func(ds, lon1, lon2, lat1, lat2):

    '''
    crop ds to region of interest
    '''
    
    ds = ds.sel(lon=slice(lon1,lon2), lat=slice(lat1,lat2))
    return ds 

# Helper function to obtain seasonal evolution snapshots from the dataset
def evolution_func(ds, ds_type='cluster', hemisphere='north', start_idx=13):

    '''
    ds - dataset to get snapshots
    ds_type - either rainfall or cluster datasets
        rainfall needs artificial dates but clusters dont which is why this step is required
    hemisphere - north or south (default = north)
        Used for deciding where to start the snapshots
    start_idx - the starting index for the snapshots (default = 13)
    '''

    # Identify the correct pentad dimension
    if ds_type == 'cluster':
        pentads_name = 'pentads'
    elif ds_type == 'precip':
        pentads_name = 'pentad'
    else:
        raise ValueError("ds_type must be 'cluster' or 'precip'")

    if hemisphere == 'south':

        # This part of the function is to start the dataset in july such that snapshots go from winter -> summer

            if ds_type == 'cluster':
                july_idx = int((ds.pentads.dt.month == 7).argmax())
        
            elif ds_type == 'precip':
                n_pentads = ds.sizes["pentad"]
                synthetic_dates = pd.date_range("2021-01-01", periods=n_pentads, freq="5D")
                july_idx = int(next(i for i, d in enumerate(synthetic_dates) if d.month == 7))

            # Reorder pentads to start in July
            ds = xr.concat([
                ds.isel({pentads_name: slice(july_idx, None)}),
                ds.isel({pentads_name: slice(None, july_idx)})
            ], dim=pentads_name)

    elif hemisphere != 'north':
        raise ValueError("hemisphere must be 'north' or 'south'")

    
    # Extract one pentad every 15 days in the seasons spring -> summer
    # indices = [13, 16, 19, 22, 25, 28, 31, 34, 37, 40, 43, 46]
    indices = [start_idx + 3*i for i in range(12)]
    evolution = ds.isel({pentads_name: indices})

    evolution = evolution.load()

    return evolution

# Helper function to plot seasonal evolution snapshots
def plot_regime_grid_rain(
    ds,
    ds_precip,
    cmap,
    ncols=4,
    n_clusters=8,
    vmin=-0.5,
    vmax=7.5,
    figsize_per_col=4.5,
    figsize_per_row=4,
    # Gridlines / axis tick labels (edge panels only)
    show_gridlines=True,
    gridline_color="white",
    gridline_alpha=0.9,
    gridline_linestyle="--",
    tick_label_fontsize=14,
    # Per-panel pentad-date label
    panel_label_fontsize=14,
    # Colourbar
    cbar_label="NEMI Cluster",
    cbar_label_fontsize=20,
    cbar_tick_fontsize=20,
    cbar_ticks=None,
    # Figure title
    title=None,
    title_fontsize=20,
):
    """Plot one panel per pentad in `ds` (a grid of nrows x ncols), sharing one
    horizontal colourbar. Gridline tick labels are only drawn on the left column
    and bottom row of the grid, like inspecting_data.ipynb's single-panel style.
    """
    n_pentads = len(ds.pentads)
    nrows = math.ceil(n_pentads / ncols)

    fig, axes = plt.subplots(
        nrows=nrows,
        ncols=ncols,
        figsize=(figsize_per_col * ncols, figsize_per_row * nrows),
        subplot_kw={"projection": ccrs.PlateCarree()},
    )
    flat_axes = np.atleast_2d(axes).flatten()

    for i, p in enumerate(ds.pentads.values):
        ax = flat_axes[i]
        row, col = divmod(i, ncols)

        ds.sel(pentads=p)["nemi_cluster"].plot(
            ax=ax,
            x="lon",
            y="lat",
            transform=ccrs.PlateCarree(),
            cmap=cmap,
            vmin=vmin,
            vmax=vmax,
            add_colorbar=False,
        )

        # Add rainfall contour corresponding to this panel
        rainfall = ds_precip.isel(pentad=i)["precipitation"].transpose("lat", "lon")

        cs = ax.contour(
            rainfall.lon,
            rainfall.lat,
            rainfall,
            levels=[5],
            colors="black",
            linewidths=3,
            transform=ccrs.PlateCarree(),
        )

        ax.clabel(
            cs,
            fmt="%g",
            fontsize=15,
        )

        ax.coastlines(color="black")
        ax.set_title(None)

        pentad_name = str(p)[:10]
        pentad_name = pd.Timestamp(p).strftime("%b %-d")
        ax.text(
            0.02, 0.96,
            pentad_name,
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=panel_label_fontsize,
            fontweight="bold",
            bbox=dict(facecolor="white", alpha=0.7, boxstyle="round,pad=0.3"),
        )

        if show_gridlines:
            is_bottom_row = (i + ncols) >= n_pentads
            is_left_col = col == 0
            gl = ax.gridlines(
                draw_labels={
                    "left": "y" if is_left_col else False,
                    "bottom": "x" if is_bottom_row else False,
                    "right": False,
                    "top": False,
                },
                linewidth=0.5,
                alpha=gridline_alpha,
                linestyle=gridline_linestyle,
                color=gridline_color,
            )
            gl.xlabel_style = {"size": tick_label_fontsize}
            gl.ylabel_style = {"size": tick_label_fontsize}

    # Hide unused axes
    for ax in flat_axes[n_pentads:]:
        ax.set_visible(False)

    # One shared colourbar
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(vmin=vmin, vmax=vmax))
    sm.set_array([])

    fig.subplots_adjust(bottom=0.2)
    cbar_ax = fig.add_axes([0.2, 0, 0.6, 0.02])
    cbar = fig.colorbar(sm, cax=cbar_ax, orientation="horizontal")
    cbar.set_label(cbar_label, fontsize=cbar_label_fontsize)
    cbar.set_ticks(cbar_ticks if cbar_ticks is not None else range(n_clusters))
    cbar.ax.tick_params(labelsize=cbar_tick_fontsize)

    if title:
        fig.suptitle(title, fontsize=title_fontsize)

    plt.tight_layout()
    plt.show()
    return fig, flat_axes