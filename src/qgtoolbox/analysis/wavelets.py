import numpy as np
import xarray as xr
import xrft

from .mathematics import *

##########################
# Energy Wavelet Densities
##########################

WAVELET_PARAMS = [
    'et', 'Etr', 'Etz', 'Etm', 
    'zt', 'Ztr', 'Ztz', 'Ztm',
    'epst', 'Epstr', 'Epstz', 'Epstm',
    'etat', 'Etatr', 'Etatz', 'Etatm',
]

def compute_energy_wavelet_density(ds, da, dim=['y', 'x']):
    k0 = 2*np.pi/da.attrs['x0']
    etx = wavelet_density(ds.ux, da, dim=dim)
    ety = wavelet_density(ds.uy, da, dim=dim)
    et = 1/k0**2 * (etx + ety)
    et.attrs['long_name'] = 'energy wavelet density'
    et.attrs['units'] = 'm^2 s^-2 / m^-2'
    return et

def compute_radial_energy_wavelet_density(ds, fftdim=['theta']):
    Etr = 2*np.pi * ds.et.mean(dim="theta") * ds.et.ks.values
    Etr.attrs['long_name'] = 'radial energy wavelet density'
    Etr.attrs['units'] = 'm^2 s^-2 / m^-1'
    return Etr

def compute_zonal_energy_wavelet_density(ds, fftdim=['ks']):
    Etz = 2*np.pi * ds.et.sel(theta=0, method='nearest') * ds.et.ks.values
    Etz.attrs['long_name'] = 'zonal energy wavelet density'
    Etz.attrs['units'] = 'm^2 s^-2 / m^-1'
    return Etz

def compute_meridional_energy_wavelet_density(ds, fftdim=['ks']):
    Etm = 2*np.pi * ds.et.sel(theta=np.pi/2, method='nearest') * ds.et.ks.values
    Etm.attrs['long_name'] = 'meridional energy wavelet density'
    Etm.attrs['units'] = 'm^2 s^-2 / m^-1'
    return Etm

def calc_energy_wavelets(ds, da):
    ds['et'] = compute_energy_wavelet_density(ds, da)
    ds['Etr'] = compute_radial_energy_wavelet_density(ds)
    ds['Etz'] = compute_zonal_energy_wavelet_density(ds)
    ds['Etm'] = compute_meridional_energy_wavelet_density(ds)
    return ds

#############################
# Enstrophy Wavelet Densities
#############################

def compute_enstrophy_wavelet_density(ds, da, dim=['y', 'x']):
    k0 = 2*np.pi/da.attrs['x0']
    zt = 1/k0**2 * wavelet_density(ds.q, da, dim=dim)
    zt.attrs['long_name'] = 'enstrophy wavelet density'
    zt.attrs['units'] = 's^-2 / m^-2'
    return zt

def compute_radial_enstrophy_wavelet_density(ds, fftdim=['theta']):
    Ztr = 2*np.pi * ds.zt.mean(dim="theta") * ds.zt.ks.values
    Ztr.attrs['long_name'] = 'radial enstrophy wavelet density'
    Ztr.attrs['units'] = 'm^2 s^-2 / m^-1'
    return Ztr

def compute_zonal_enstrophy_wavelet_density(ds, fftdim=['ks']):
    Ztz = 2*np.pi * ds.zt.sel(theta=0, method='nearest') * ds.zt.ks.values
    Ztz.attrs['long_name'] = 'zonal enstrophy wavelet density'
    Ztz.attrs['units'] = 'm^2 s^-2 / m^-1'
    return Ztz

def compute_meridional_enstrophy_wavelet_density(ds, fftdim=['ks']):
    Ztm = 2*np.pi * ds.zt.sel(theta=np.pi/2, method='nearest') * ds.zt.ks.values
    Ztm.attrs['long_name'] = 'meridional enstrophy wavelet density'
    Ztm.attrs['units'] = 'm^2 s^-2 / m^-1'
    return Ztm

def calc_enstrophy_wavelets(ds, da):
    ds['zt'] = compute_enstrophy_wavelet_density(ds, da)
    ds['Ztr'] = compute_radial_enstrophy_wavelet_density(ds)
    ds['Ztz'] = compute_zonal_enstrophy_wavelet_density(ds)
    ds['Ztm'] = compute_meridional_enstrophy_wavelet_density(ds)
    return ds

#################
# Energy Transfer
#################

def compute_energy_wavelet_transfer(ds, da, dim=['y', 'x']):
    k0 = 2*np.pi/da.attrs['x0']
    epstx = wavelet_transfer(ds.ux, ds.ux, ds.uy, da, dim=['y', 'x'])
    epsty = wavelet_transfer(ds.uy, ds.ux, ds.uy, da, dim=['y', 'x'])
    epst = 1/k0**2 * (epstx + epsty)
    epst.attrs['long_name'] = 'energy wavelet transfer'
    epst.attrs['units'] = 'm^2 s^-2 / (s m^-2)'
    return epst

def compute_radial_energy_wavelet_transfer(ds, fftdim=['theta']):
    Epstr = 2*np.pi * ds.epst.mean(dim="theta") * ds.epst.ks.values
    Epstr.attrs['long_name'] = 'radial energy wavelet transfer'
    Epstr.attrs['units'] = 'm^2 s^-2 / (s m^-1)'
    return Epstr

def compute_zonal_energy_wavelet_transfer(ds, fftdim=['ks']):
    Epstz = 2*np.pi * ds.epst.sel(theta=0, method='nearest') * ds.epst.ks.values
    Epstz.attrs['long_name'] = 'zonal energy wavelet transfer'
    Epstz.attrs['units'] = 'm^2 s^-2 / (s m^-1)'
    return Epstz

def compute_meridional_energy_wavelet_transfer(ds, fftdim=['ks']):
    Epstm = 2*np.pi * ds.epst.sel(theta=np.pi/2, method='nearest') * ds.epst.ks.values
    Epstm.attrs['long_name'] = 'meridional energy wavelet transfer'
    Epstm.attrs['units'] = 'm^2 s^-2 / (s m^-1)'
    return Epstm

def calc_energy_transfer_wavelets(ds, da):
    ds['epst'] = compute_energy_wavelet_transfer(ds, da)
    ds['Epstr'] = compute_radial_energy_wavelet_transfer(ds)
    ds['Epstz'] = compute_zonal_energy_wavelet_transfer(ds)
    ds['Epstm'] = compute_meridional_energy_wavelet_transfer(ds)
    return ds

####################
# Enstrophy Transfer
####################

def compute_enstrophy_wavelet_transfer(ds, da, dim=['y', 'x']):
    k0 = 2*np.pi/da.attrs['x0']
    etat = 1/k0**2  * wavelet_transfer(ds.q, ds.ux, ds.uy, da, dim=['y', 'x'])
    etat.attrs['long_name'] = 'enstrophy wavelet transfer'
    etat.attrs['units'] = 's^-2 / (s m^-2)'
    return etat

def compute_radial_enstrophy_wavelet_transfer(ds, fftdim=['theta']):
    Etatr = 2*np.pi * ds.etat.mean(dim="theta") * ds.etat.ks.values
    Etatr.attrs['long_name'] = 'radial enstrophy wavelet transfer'
    Etatr.attrs['units'] = 's^-2 / (s m^-1)'
    return Etatr

def compute_zonal_enstrophy_wavelet_transfer(ds, fftdim=['ks']):
    Etatz = 2*np.pi * ds.etat.sel(theta=0, method='nearest') * ds.etat.ks.values
    Etatz.attrs['long_name'] = 'zonal enstrophy wavelet transfer'
    Etatz.attrs['units'] = 's^-2 / (s m^-1)'
    return Etatz

def compute_meridional_enstrophy_wavelet_transfer(ds, fftdim=['ks']):
    Etatm = 2*np.pi * ds.etat.sel(theta=np.pi/2, method='nearest') * ds.etat.ks.values
    Etatm.attrs['long_name'] = 'meridional enstrophy wavelet transfer'
    Etatm.attrs['units'] = 's^-2 / (s m^-1)'
    return Etatm

def calc_enstrophy_transfer_wavelets(ds, da):
    ds['etat'] = compute_enstrophy_wavelet_transfer(ds, da)
    ds['Etatr'] = compute_radial_enstrophy_wavelet_transfer(ds)
    ds['Etatz'] = compute_zonal_enstrophy_wavelet_transfer(ds)
    ds['Etatm'] = compute_meridional_enstrophy_wavelet_transfer(ds)
    return ds

##########
# Pipeline
##########

def calc_wavelets_all(ds, da):
    ds_all = calc_energy_wavelets(ds, da)
    ds_all = calc_enstrophy_wavelets(ds_all, da)
    ds_all = calc_energy_transfer_wavelets(ds_all, da)
    ds_all = calc_enstrophy_transfer_wavelets(ds_all, da)
    ds_wt_all = ds_all[WAVELET_PARAMS]
    return ds_wt_all

def calc_wavelets(ds, da):
    scalogram = da.attrs['scalogram']
    if scalogram == 'average':
        dim = ['x','y']
    elif scalogram == 'zonal':
        dim = ['x']
    elif scalogram == 'meridional':
        dim = ['y']
    elif scalogram == 'full':
        dim = []
    else:
        raise Warning(f"There is no implementation of {scalogram} scalogram for wavelets")
    ds_wt_all = calc_wavelets_all(ds, da)
    ds_wt_mean = ds_wt_all.mean(dim=dim)
    ds = ds.assign(ds_wt_mean)
    for key, value in da.attrs.items():
        ds.attrs[f"wavelet.{key}"] = value
    return ds