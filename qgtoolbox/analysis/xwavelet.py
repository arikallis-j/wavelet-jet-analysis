import warnings
import operator
import sys
import functools as ft
from functools import reduce

import numpy as np
import xarray as xr
import pandas as pd
import xrft
from scipy.special import expi

def expi_exp(x, border=50):
    x_true = np.where(x < border, x, 1.0)
    x_asymp = np.where(x >= border, x, 1.0)
    f_true = np.exp(-x_true) * expi(x_true)
    f_asymp = 1/x_asymp
    return np.where(x < border, f_true, f_asymp)

def dft2(v, dim=['y', 'x']):
    vh = xrft.fft(v, dim=dim)
    vh = vh.assign_coords({
        'freq_x': 2 * np.pi * vh.freq_x,
        'freq_y': 2 * np.pi * vh.freq_y,
    }).rename({'freq_x': 'kx', 'freq_y': 'ky'})
    return vh

def idft2(vh, dim=['ky', 'kx']):
    vh = vh.assign_coords({
        'kx': vh.kx / (2 * np.pi),
        'ky': vh.ky / (2 * np.pi),
    }).rename({'kx': 'freq_x', 'ky': 'freq_y'})
    lag_y, lag_x = vh.freq_y.attrs.get('direct_lag', 0.0), vh.freq_x.attrs.get('direct_lag', 0.0)
    v = xrft.ifft(vh, dim=['freq_y', 'freq_x'], lag=[lag_y, lag_x])
    return v

def _diff_coord(coord):
    """Returns the difference as a `xarray.DataArray`."""

    v0 = coord.values[0]
    calendar = getattr(v0, "calendar", None)
    if calendar:
        import cftime

        ref_units = "seconds since 1800-01-01 00:00:00"
        decoded_time = cftime.date2num(coord, ref_units, calendar)
        coord = xr.DataArray(decoded_time, dims=coord.dims, coords=coord.coords)
        return np.diff(coord)
    elif pd.api.types.is_datetime64_dtype(v0):
        return np.diff(coord).astype("timedelta64[s]").astype("f8")
    else:
        return np.diff(coord)

def _delta(da, dim):
    """Returns the grid spacing"""

    delta_x = []
    for d in dim:
        diff = _diff_coord(da[d])
        delta = np.abs(diff[0])

        if delta == 0.0:
            raise ValueError(
                "Can't take wavelet transform because spacing in coordinate %s is zero"
                % d
            )
        delta_x.append(delta)

    return delta_x

def _morlet2(x0, ntheta, a, s, y, x, gamma, n_morlet=1, n_img=1, **kwargs):
    k0 = n_morlet / x0
    gamma_x, gamma_y = gamma

    # compute morlet wavelet
    th = np.arange(int(ntheta / 2)) * 2.0 * np.pi / ntheta
    th = xr.DataArray(th, dims=["angle"], coords={"angle": th})

    if "angle" in kwargs:
        for k, v in kwargs.items():
            chunk = {k: v}
            th = th.chunk(chunk)

    # shifted positions
    Lx = x[-1] - x[0] + (x[1] - x[0])  # полная длина домена
    Ly = y[-1] - y[0] + (y[1] - y[0])


    dx0 = x - gamma_x
    dy0 = y - gamma_y

    dx0 = dx0 - Lx * np.round(dx0 / Lx)
    dy0 = dy0 - Ly * np.round(dy0 / Ly)

    m = 0
    for jx in range(-n_img, n_img + 1):
        for jy in range(-n_img, n_img + 1):
            dx = dx0 + jx * Lx
            dy = dy0 + jy * Ly
            yp = np.sin(th) * s**-1 * dy
            xp = np.cos(th) * s**-1 * dx
            arg1 = 2j * np.pi * k0 * (yp - xp)
            arg2 = -(dx**2 + dy**2) / 2 / s**2 / x0**2
            m = m + a * np.exp(arg1) * np.exp(arg2)

    return m, th

def _morlet2_hat(x0, ntheta, a, s, ky, kx, n_morlet=1, **kwargs):
    k0 = n_morlet / x0

    # compute morlet wavelet
    th = np.arange(int(ntheta / 2)) * 2.0 * np.pi / ntheta
    th = xr.DataArray(th, dims=["angle"], coords={"angle": th})

    if "angle" in kwargs:
        for k, v in kwargs.items():
            chunk = {k: v}
            th = th.chunk(chunk)

    Kx = - np.cos(th) * 2*np.pi*k0/s 
    Ky = + np.sin(th) * 2*np.pi*k0/s

    arg1 = 2 * np.pi * s**2 * x0**2
    arg2 = - s**2 * x0**2 * ((Kx - kx)**2 + (Ky - ky)**2) / 2
    m = a * arg1 * np.exp(arg2)
    
    return m, th

def C_xi(x0, a=1.0, n_morlet=1):
    X = 4 * np.pi**2 * n_morlet**2
    A = (a * 2 * np.pi * x0**2)**2 * n_morlet**2
    return A * np.pi * expi_exp(X)

def cwt2(da, s, dim=None, x0=50e3, a=1.0, ntheta=16, wtype="morlet", gamma=(0,0), center=True, n_morlet=1, n_img=1, **kwargs):
    r"""
    Compute continuous two-dimensional wavelet transform of da. Default is the Morlet wavelet.
    Scale :math:`s` is dimensionless.

    Parameters
    ----------
    da : `xarray.DataArray`
        The data to be transformed.
    s : `xarray.DataArray`
        One-dimensional array with scaling parameter.
    dim : str or sequence of str, optional
        The dimensions along which to take the transformation. If `None`, all
        dimensions will be transformed. If the inputs are dask arrays, the
        arrays must not be chunked along these dimensions.
    x0 : float
        Characteristic length scale.
    a : float
        Amplitude of wavelet.
    ntheta : int
        Number of azimuthal angles the wavelet transform is taken over.
    wtype : str
        Type of wavelet.

    Returns
    -------
    dawt : `xarray.DataArray`
        The output of the wavelet transformation, with appropriate dimensions.
    """

    if dim is None:
        dim = list(da.dims)
    else:
        if isinstance(dim, str):
            dim = [dim]

    if len(dim) != 2:
        raise ValueError("The transformed dimensions should be two-dimensional.")

    sdim = s.dims[0]

    # the axes along which to take wavelets
    axis_num = [da.get_axis_num(d) for d in dim]

    N = [da.shape[n] for n in axis_num]

    delta_x = _delta(da, dim)

    # grid parameters
    if center:
        y = da[da.dims[axis_num[-2]]] - da[da.dims[axis_num[-2]]].mean()
        x = da[da.dims[axis_num[-1]]] - da[da.dims[axis_num[-1]]].mean()
        gamma = (gamma[0] - da[dim[-1]].mean(), gamma[1] - da[dim[-2]].mean())
    else:
        y = da[da.dims[axis_num[-2]]]
        x = da[da.dims[axis_num[-1]]]

    if wtype == "morlet":
        wavelet, phi = _morlet2(x0, ntheta, a, s, y, x, gamma, n_morlet, n_img, **kwargs)
    else:
        raise NotImplementedError("Only the Morlet wavelet is implemented for now.")

    dawt = (da * np.conj(wavelet)).sum(dim, skipna=True) * np.prod(delta_x) / s
    dawt = dawt.drop_vars(sdim)
    dawt[sdim] = x0 * s / n_morlet 
    return dawt

def fcwt2(da, s, dim=None, x0=50e3, a=1.0, ntheta=16, wtype="morlet", n_morlet=1, **kwargs):
    r"""
    Compute continuous two-dimensional wavelet transform of da. Default is the Morlet wavelet.
    Scale :math:`s` is dimensionless.

    Parameters
    ----------
    da : `xarray.DataArray`
        The data to be transformed.
    s : `xarray.DataArray`
        One-dimensional array with scaling parameter.
    dim : str or sequence of str, optional
        The dimensions along which to take the transformation. If `None`, all
        dimensions will be transformed. If the inputs are dask arrays, the
        arrays must not be chunked along these dimensions.
    x0 : float
        Characteristic length scale.
    a : float
        Amplitude of wavelet.
    ntheta : int
        Number of azimuthal angles the wavelet transform is taken over.
    wtype : str
        Type of wavelet.

    Returns
    -------
    dawt : `xarray.DataArray`
        The output of the wavelet transformation, with appropriate dimensions.
    """

    if dim is None:
        dim = list(da.dims)
    else:
        if isinstance(dim, str):
            dim = [dim]

    if len(dim) != 2:
        raise ValueError("The transformed dimensions should be two-dimensional.")

    sdim = s.dims[0]

    da_hat = dft2(da, dim=dim)

    # grid parameters
    ky = da_hat.ky
    kx = da_hat.kx

    if wtype == "morlet":
        wavelet_hat, phi = _morlet2_hat(x0, ntheta, a, s, ky, kx, n_morlet, **kwargs)
    else:
        raise NotImplementedError("Only the Morlet wavelet is implemented for now.")
        
    dawt_hat = da_hat * np.conj(wavelet_hat)
    dawt = idft2(dawt_hat, dim=['ky', 'kx']).assign_coords({'y': da.y, 'x': da.x}) / s
    dawt = dawt.drop_vars(sdim)
    dawt[sdim] = x0 * s / n_morlet 
    return dawt
