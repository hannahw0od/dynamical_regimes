# Python utilities for frequent use
# Some are written by Arijeet and some are taken from web
# ---------------------------------------------------------------

from scipy import special,stats,signal
import numpy as np
import xarray as xr
import pandas as pd
import matplotlib.pyplot as plt

"""
Functions for detrending xarray data.
"""
# https://xrft.readthedocs.io/en/latest/_modules/xrft/detrend.html

import numpy as np
import xarray as xr
import scipy.signal as sps
import scipy.linalg as spl

def cluster_lab_to_dataarray(lab,lat,lon,name='data_array'):

    ny = len(lat)
    nx = len(lon)
    cluster_index = lab 
    clustermap = np.reshape(cluster_index, [ny, nx])
    cluster_da = xr.DataArray(clustermap, 
    coords={'lat': lat,'lon': lon})
    cluster_da = cluster_da.rename(name)
    return cluster_da

def psd_conf(x,cf=0.9):
    
    """This function calculates and plots power spectral density,
    lag-1 red noise spectra and chi square confidence intervals
    x is input time series: numpy array/pandas series
	28/3/19"""

    ci = pd.Series(x)
    alpha = ci.autocorr(lag=1); N = len(ci); n = int(N/2.0)
    mkov = []; N = len(ci)
    for k in range(n):
        tmp = (1-alpha**2)/(1+alpha**2-2*alpha*np.cos(2*np.pi*k/N))
        mkov.append(tmp)
        
    
    f, Pxx_den = signal.periodogram(ci, 1,return_onesided=True,scaling='density')
    mkov = (1)/(1+alpha**2-2*alpha*np.cos(2*np.pi*f))
    sum1 = sum(mkov); sum2 = sum(Pxx_den); scale = sum2/sum1
    rnoise_spec = np.asanyarray(mkov) * scale
    #rnoise_spec.shape

    # generate chi square percentiles
    vals = stats.chi2.ppf([0.1,cf], 1) ## 10th and 90th percentile
    cf10=(rnoise_spec)*vals[0]
    cf95=(rnoise_spec)*vals[1]

    fig, ax = plt.subplots(figsize=(20,8))

    ax.plot(1/f,Pxx_den,color='black')
    ax.plot(1/f[0:n],rnoise_spec,color='red',label='red noise')
    ax.plot(1/f[0:n],cf95,color='green',linestyle='--',label='95th percentile')
    ax.plot(1/f[0:n],cf10,color='blue',linestyle='--',label='10th percentile')
    ax.set_xlabel('Period')
    ax.set_ylabel('Power')
    ax.legend()
    plt.close()

    return f,Pxx_den,rnoise_spec,cf95,cf10,n


def linregress(x, y):
    # Wrapper around scipy linregress to use in apply_ufunc
    slope, intercept, r_value, p_value, std_err = stats.linregress(x, y)
    return np.array([slope, intercept, r_value, p_value, std_err])


def pcor(x,y,z):
    
    rxy = correlation(x,y,dim='time')
    ryz = correlation(y,z,dim='time')
    rxz = correlation(x,z,dim='time')
    rxz_sq = rxz**2
    ryz_sq = ryz**2
    a = np.sqrt(1-rxz_sq)
    b = np.sqrt(1-ryz_sq)
    res = ( rxy - (rxz*ryz) )/ (a*b)
    
    return res

def detrend_dim(da, dim, deg=1):
    # detrend along a single dimension
    p = da.polyfit(dim=dim, deg=deg)
    fit = xr.polyval(da[dim], p.polyfit_coefficients)
#     return fit,da - fit
    return da - fit


def detrend(da, dim, detrend_type="linear"):
    """Detrend a DataArray

    Parameters
    ----------
    da : xarray.DataArray
        The data to detrend
    dim : str or list
        Dimensions along which to apply detrend.
        Can be either one dimension or a list with two dimensions.
        Higher-dimensional detrending is not supported.
        If dask data are passed, the data must be chunked along dim.
    detrend_type : {'constant', 'linear'}
        If ``constant``, a constant offset will be removed from each dim.
        If ``linear``, a linear least-squares fit will be estimated and removed
        from the data.

    Returns
    -------
    da : xarray.DataArray
        The detrended data.

    Notes
    -----
    This function will act lazily in the presence of dask arrays on the
    input.
    """

    if dim is None:
        dim = list(da.dims)
    else:
        if isinstance(dim, str):
            dim = [dim]

    if detrend_type not in ["constant", "linear", None]:
        raise NotImplementedError(
            "%s is not a valid detrending option. Valid "
            "options are: 'constant','linear', or None." % detrend_type
        )

    if detrend_type is None:
        return da
    elif detrend_type == "constant":
        return da - da.mean(dim=dim)
    elif detrend_type == "linear":
        data = da.data
        axis_num = [da.get_axis_num(d) for d in dim]
        chunks = getattr(data, "chunks", None)
        if chunks:
            axis_chunks = [data.chunks[a] for a in axis_num]
            if not all([len(ac) == 1 for ac in axis_chunks]):
                raise ValueError("Contiguous chunks required for detrending.")
        if len(dim) == 1:
            dt = xr.apply_ufunc(
                sps.detrend,
                da,
                axis_num[0],
                output_dtypes=[da.dtype],
                dask="parallelized",
            )
        elif len(dim) == 2:
            dt = xr.apply_ufunc(
                _detrend_2d_ufunc,
                da,
                input_core_dims=[dim],
                output_core_dims=[dim],
                output_dtypes=[da.dtype],
                vectorize=True,
                dask="parallelized",
            )
        else:  # pragma: no cover
            raise NotImplementedError(
                "Only 1D and 2D detrending are implemented so far."
            )

    return dt



def _detrend_2d_ufunc(arr):
    assert arr.ndim == 2
    N = arr.shape

    col0 = np.ones(N[0] * N[1])
    col1 = np.repeat(np.arange(N[0]), N[1]) + 1
    col2 = np.tile(np.arange(N[1]), N[0]) + 1
    G = np.stack([col0, col1, col2]).transpose()

    d_obs = np.reshape(arr, (N[0] * N[1], 1))
    m_est = np.dot(np.dot(spl.inv(np.dot(G.T, G)), G.T), d_obs)
    d_est = np.dot(G, m_est)
    linear_fit = np.reshape(d_est, N)
    return arr - linear_fit

def covariance(x, y, dim=None):
    valid_values = x.notnull() & y.notnull()
    valid_count = valid_values.sum(dim)

    demeaned_x = (x - x.mean(dim)).fillna(0)
    demeaned_y = (y - y.mean(dim)).fillna(0)
    
    return xr.dot(demeaned_x, demeaned_y, dims=dim) / valid_count

def correlation(x, y, dim=None):
    # dim should default to the intersection of x.dims and y.dims
    return covariance(x, y, dim) / (x.std(dim) * y.std(dim))

# https://github.com/NCAR/esmlab/blob/master/esmlab/statistics.py
def compute_corr_significance(r, N):
    """ Compute statistical significance for a pearson correlation between
        two xarray objects.
    Parameters
    ----------
    r : `xarray.DataArray` object
        correlation coefficient between two time series.
    N : int
        length of time series being correlated.
    Returns
    -------
    pval : float
        p value for pearson correlation.
    """
    df = N - 2
    t_squared = r ** 2 * (df / ((1.0 - r) * (1.0 + r)))
    # method used in scipy, where `np.fmin` constrains values to be
    # below 1 due to errors in floating point arithmetic.
    pval = special.betainc(0.5 * df, 0.5, np.fmin(df / (df + t_squared), 1.0))
    return xr.DataArray(pval, coords=t_squared.coords, dims=t_squared.dims)

def low_pass_weights(window, cutoff):
    """Calculate weights for a low pass Lanczos filter.
    Args:
    window: int
        The length of the filter window.
    cutoff: float
        The cutoff frequency in inverse time steps.
    """
    order = ((window - 1) // 2 ) + 1
    nwts = 2 * order + 1
#     print(nwts)
    
#     nwts = window
    
    w = np.zeros([nwts])
    n = nwts // 2
    w[n] = 2 * cutoff
    k = np.arange(1., n)
    sigma = np.sin(np.pi * k / n) * n / (np.pi * k)
    firstfactor = np.sin(2. * np.pi * cutoff * k) / (np.pi * k)
    w[n-1:0:-1] = firstfactor * sigma
    w[n+1:-1] = firstfactor * sigma
#     print(len(w[1:-1]))
    return w[1:-1]



#http://www.nicolasbarrier.fr/sphinx/build/html/_modules/nbtools/ts.html
def high_pass_weights(window, cutoff):
    """Calculate weights for a low pass Lanczos filter.

    Args:

    window: int
        The length of the filter window.

    cutoff: float
        The cutoff frequency in inverse time steps.

    """
    order = ((window - 1) // 2 ) + 1
    nwts = 2 * order + 1
    w = np.zeros([nwts])
    n = nwts // 2
    w[n] = 1-2 * cutoff
    k = np.arange(1., n)
    sigma = np.sin(np.pi * k / n) * n / (np.pi * k)
    firstfactor = np.sin(2. * np.pi * cutoff * k) / (np.pi * k)
    w[n-1:0:-1] = -firstfactor * sigma
    w[n+1:-1] = -firstfactor * sigma
    return w[1:-1]

def bandpass_weights(cutin,cutoff, window):

    """Calculate weights for a band pass Lanczos filter.

    Args: cutoff > cutin  (frequency)

    window: int
        The length of the filter window.

    cutoff: float
        The cutoff frequency in inverse time steps.
    
    """
    if cutin > cutoff:
        print('Error:-cut-in frequency must be less than cut-off frequency')
        return
    if window < 2*(1.3/(cutoff - cutin)):
        print('number of weights must be greater than',2*(1.3/(cutoff -cutin)),' 2*(1.3/(cutoff -cutin))')
        return


    order = ((window - 1) // 2 ) + 1
    nwts = 2 * order + 1
    w = np.zeros([nwts])
    n = nwts // 2
    w[n] = 2.0*(cutoff-cutin)
    k = np.arange(1., n)
    sigma = np.sin(np.pi * k / n) * n / (np.pi * k)
    firstfactor = (np.sin(2. * np.pi * cutoff * k) - np.sin(2. * np.pi * cutin * k)) / (np.pi * k)
    w[n-1:0:-1] = firstfactor * sigma
    w[n+1:-1] = firstfactor * sigma
    return w[1:-1]


def year_to_time(da):
    """ Renames time dimension
        year dimension appears after a groupby mean
        Useful to rename it to time
    """
    da.reset_index(['year'], drop = True)
    da_adjusted = da.rename({'year': 'time'})
    return da_adjusted   



def rolling_avg(da,weights,window,dropna=True):

    """ Performs weighted rolling mean
        Usually weights are provided from Lanczos lp/hp/bp filter weights
    """

    weights = xr.DataArray(weights,dims=['window'])

    if 'year' in da.coords:
        
        da_c = year_to_time(da)

        if dropna:
            da_rolling_mean = da_c.rolling(time=window, center=True).construct('window').dot(weights).dropna("time",how='all')
        else:
            da_rolling_mean = da_c.rolling(time=window, center=True).construct('window').dot(weights)
    else:

        if dropna:
            da_rolling_mean = da.rolling(time=window, center=True).construct('window').dot(weights).dropna("time",how='all')
        else:
            da_rolling_mean = da.rolling(time=window, center=True).construct('window').dot(weights)

    return da_rolling_mean

def composites(idx,da,bound=1.0):

    """ Creates composites given a normalised index
        Positive composites: index > 1 sd
        Negative composites: index < -1 sd
    """
    a = []; b =[]
    
    for i in range(len(idx)-1):
        if (idx[i] > bound) :
            a.append(idx[i])

    for i in range(len(idx)-1):
        if (idx[i] < -bound) :
            b.append(idx[i])           
           
    da_p = xr.concat(a,dim='time') # positive index
    da_n = xr.concat(b,dim='time') # negative index

    if 'year' in da.coords:
        da_c = year_to_time(da) 
        high_comp = da_c.sel(time=da_p.time).mean('time')
        low_comp = da_c.sel(time=da_n.time).mean('time')
    
    else:
        high_comp = da.sel(time=da_p.time).mean('time')
        low_comp = da.sel(time=da_n.time).mean('time')
        
        

    (statistic_pos,pvalue_pos) = stats.ttest_ind(da,da.sel(time=da_p.time),axis=0)
    (statistic_neg,pvalue_neg) = stats.ttest_ind(da,da.sel(time=da_n.time),axis=0)
    
    pos_pval = xr.DataArray(data=pvalue_pos, dims=["lat", "lon"], coords=[da.lat,da.lon])
    neg_pval = xr.DataArray(data=pvalue_neg, dims=["lat", "lon"], coords=[da.lat,da.lon])
    
    return high_comp, low_comp, pos_pval, neg_pval
    
# ds = ds.rename({'LONGITUDE': 'lon', 'LATITUDE': 'lat'})    

def wgt_areaave(da,weighted=True):

    if weighted:
        lat = da.lat
        weights = np.cos(np.deg2rad(lat))
        weights.name = "weights"
        da_weighted = da.weighted(weights)
        da_areaave = da_weighted.mean(("lon", "lat"))
    else:
        da_areaave = da.mean(("lon", "lat"))

    return da_areaave    
 

def region_subset(ds,latS,latN,lonL,lonR):

    """
    Quick subset by region
    """
    
    if ('lat','lon') in ds.coords:

        lat = ds.coords['lat']
        lon = ds.coords['lon']

        ds_subset = ds.sel(dict(
            lon=lon[(lon >= lonL) & (lon <= lonR)], lat=lat[(lat >= latS) & (lat <= latN)])
        )

    else:

        coords_list = ds.coords
        coords_array = np.asarray(coords_list)
        lat_string = coords_array[1]
        lon_string = coords_array[2]

        ds = ds.rename({lon_string: 'lon', lat_string: 'lat'})
        lon = ds.lon; lat = ds.lat

        ds_subset = ds.sel(dict(
            lon=lon[(lon >= lonL) & (lon <= lonR)], lat=lat[(lat >= latS) & (lat <= latN)])
        )

    return ds_subset


def lonFlip(ds):

    """
    Flips the longitude values either to (-180 to 180) or (0 to 360)
    """

       
    lon = ds.lon; lat = ds.lat

    if lon.min() < 1:

        ds.coords['lon'] = (ds.coords['lon'] + 180) % 360 - 180
        ds_flip = ds.sortby(ds.lon)

    else:

        ds.coords['lon'] = (ds.coords['lon']) % 360 
        ds_flip = ds.sortby(ds.lon)        

    return ds_flip


def djf_mean(xmon):
    """
    It loses the last years December
    If the year starts from 1901 and ends in 2012
    The resulting array will have time from 1902 to 2012
    1902 contains 1901's Dec and 1902's Jan and Feb
    2012 contains 2011's Dec and 2012's Jan and Feb
    So each year's value is average of previous year's Dec and current year's Jan and feb
    """
    xsum = []
    ntim = len(xmon)
    for i in np.arange(11,ntim-12,12):
        xsum.append( ( xmon[i,:,:] + xmon[i+1,:,:] + xmon[i+2,:,:] )/3.0 )
        
    return xr.concat(xsum,dim='time')

def djfm_mean(xmon):
    """
    It loses the last years December
    If the year starts from 1901 and ends in 2012
    The resulting array will have time from 1902 to 2012
    1902 contains 1901's Dec and 1902's Jan and Feb
    2012 contains 2011's Dec and 2012's Jan and Feb
    So each year's value is average of previous year's Dec and current year's Jan and feb
    """
    xsum = []
    ntim = len(xmon)
    for i in np.arange(11,ntim-12,12):
        xsum.append( ( xmon[i,:,:] + xmon[i+1,:,:] + xmon[i+2,:,:] + xmon[i+3,:,:] )/4.0 )
        
    return xr.concat(xsum,dim='time')

# https://stackoverflow.com/questions/52108417/how-to-apply-linear-regression-to-every-pixel-in-a-large-multi-dimensional-array

def lag_linregress_3D(x, y, lagx=0, lagy=0):
    """
Input: Two xr.Datarrays of any dimensions with the first dim being time. 
Thus the input data could be a 1D time series, or for example, have three 
dimensions (time,lat,lon). 
Datasets can be provided in any order, but note that the regression slope 
and intercept will be calculated for y with respect to x.
Output: Covariance, correlation, regression slope and intercept, p-value, 
and standard error on regression between the two datasets along their 
aligned time dimension.  
Lag values can be assigned to either of the data, with lagx shifting x, and
lagy shifting y, with the specified lag amount. 
    """ 
#1. Ensure that the data are properly alinged to each other. 
    x,y = xr.align(x,y)

#2. Add lag information if any, and shift the data accordingly
    if lagx!=0:

    # If x lags y by 1, x must be shifted 1 step backwards. 
    # But as the 'zero-th' value is nonexistant, xr assigns it as invalid 
    # (nan). Hence it needs to be dropped
        x   = x.shift(time = -lagx).dropna(dim='time')

    # Next important step is to re-align the two datasets so that y adjusts
    # to the changed coordinates of x
        x,y = xr.align(x,y)

    if lagy!=0:
        y   = y.shift(time = -lagy).dropna(dim='time')
        x,y = xr.align(x,y)

#3. Compute data length, mean and standard deviation along time axis: 
    n = y.notnull().sum(dim='time')
    xmean = x.mean(axis=0)
    ymean = y.mean(axis=0)
    xstd  = x.std(axis=0)
    ystd  = y.std(axis=0)

#4. Compute covariance along time axis
    cov   =  np.sum((x - xmean)*(y - ymean), axis=0)/(n)

#5. Compute correlation along time axis
    cor   = cov/(xstd*ystd)

#6. Compute regression slope and intercept:
    slope     = cov/(xstd**2)
    intercept = ymean - xmean*slope  

#7. Compute P-value and standard error
#Compute t-statistics
    tstats = cor*np.sqrt(n-2)/np.sqrt(1-cor**2)
    stderr = slope/tstats

    from scipy.stats import t
    pval   = t.sf(tstats, n-2)*2
    pval   = xr.DataArray(pval, dims=cor.dims, coords=cor.coords)

    return cov,cor,slope,intercept,pval,stderr


def plot_map(da):

    import numpy as np
    import matplotlib 
    import matplotlib.pyplot as plt
    import cartopy.crs as ccrs
    nc = da.max()
    clevs = np.arange(0,nc+1,1)
    
    fig = plt.figure(figsize=(15, 9.5))
    proj = ccrs.PlateCarree(central_longitude=180)
    asp = 2.5
    ax1 = plt.subplot(231, projection=proj,aspect=asp)
    
    cm = plt.cm.Spectral_r
    cm = plt.cm.tab10
    
    f1 = da.plot.contourf(ax=ax1,levels=clevs,transform=ccrs.PlateCarree(),add_colorbar=False,extend='both',cmap=cm)
    
    import matplotlib.ticker as mticker
    from cartopy.mpl.gridliner import LONGITUDE_FORMATTER, LATITUDE_FORMATTER
    gl = ax1.gridlines(crs=ccrs.PlateCarree(), draw_labels=False,
                        linewidth=1, color='black', alpha=0.2, linestyle='--')
    
    gl.top_labels = False
    gl.right_labels = False
    gl.bottom_labels = True
    
    gl.xlines = True
    gl.ylines = True
    
    gl.left_labels = True
    # gl.xlabels_bottom = True
    # gl.xlocator = mticker.FixedLocator([0,90,180,270,360])
    gl.xformatter = LONGITUDE_FORMATTER
    gl.yformatter = LATITUDE_FORMATTER
    gl.xlabel_style = {'size': 12, 'color': 'black'}
    gl.ylabel_style = {'size': 12, 'color': 'black'}    
    # ax1.coastlines(linewidth=0.8)
    
    
    cbar=fig.colorbar(f1, ax=[ax1], use_gridspec=True, orientation = 'horizontal',fraction=0.15, pad=0.08, aspect=40, shrink=1)
    # cbar.set_label('clusters' ,fontsize=20)
    
    # clevs = np.arange(0,nc,1)
    # loc = clevs + 0.5
    # cbar.set_ticks(loc)
    # cbar.set_ticklabels(clevs)
    
    plt.axvline(0,color='black',linewidth=2)
    # plt.title('NEMI clusters :\n '+str(n_ens)+' ensembles',size=15,loc='left')
    # plt.title(str(nc+1)+' clusters',size=15,loc='right')
    # plt.title('ERA5: 1979-2023',y=1.2,size=25)

    print(clevs)



