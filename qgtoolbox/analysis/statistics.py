import numpy as np
import xarray as xr
import xrft

from .mathematics import inv_laplasian, gradient, zonal_mean, meridional_mean

########
# Fields
########

def compute_streamfunction(ds):
    p = inv_laplasian(ds.q)
    p.attrs['long_name'] = 'streamfunction'
    p.attrs['units'] = 'm^2 s^-1'
    return p

def compute_zonal_velocity(ds):
    gradx_p, grady_p = gradient(ds.p)
    ux = - grady_p
    ux.attrs['long_name'] = 'zonal velocity'
    ux.attrs['units'] = 'm s^-1'
    return ux

def compute_meridional_velocity(ds):
    gradx_p, grady_p = gradient(ds.p)
    uy = + gradx_p
    uy.attrs['long_name'] = 'meridional velocity'
    uy.attrs['units'] = 'm s^-1'
    return uy

def calc_fields(ds):
    ds['p']  = compute_streamfunction(ds)
    ds['ux']  = compute_zonal_velocity(ds)
    ds['uy']  = compute_meridional_velocity(ds)
    return ds

###########
# Densities
###########

def compute_energy_field(ds):
    e = (ds.ux**2 + ds.uy**2) / 2
    e.attrs['long_name'] = 'energy'
    e.attrs['units'] = 'm^2 s^-2'
    return e

def compute_enstrophy_field(ds):
    z = (ds.q**2) / 2
    z.attrs['long_name'] = 'enstrophy'
    z.attrs['units'] = 's^-2'
    return z

def compute_energy_density(ds):
    L = 2*np.pi
    rho_e = 1/L**2 * (ds.ux**2 + ds.uy**2) / 2
    rho_e.attrs['long_name'] = 'energy density'
    rho_e.attrs['units'] = 'm^2 s^-2 / m^2'
    return rho_e

def compute_enstrophy_density(ds):
    L = 2*np.pi
    rho_z = 1/L**2 * (ds.q**2) / 2
    rho_z.attrs['long_name'] = 'enstrophy density'
    rho_z.attrs['units'] = 's^-2 / m^2'
    return rho_z

def calc_densities(ds):
    ds['e'] = compute_energy_density(ds)
    ds['z'] = compute_enstrophy_density(ds)
    return ds

############
# Indicators
############

def compute_absolute_velocity(ds):
    av = np.sqrt(ds.ux**2 + ds.uy**2)
    av.attrs['long_name'] = 'absolute velocity'
    av.attrs['units'] = 'm s^-1'
    return av

def compute_potential_vorticity(ds):
    qp = ds.q + ds.attrs['model.beta'] * (ds.y - ds.y.mean())
    qp.attrs['long_name'] = 'potential vorticity'
    qp.attrs['units'] = 's^-1'
    return qp

def calc_indicators(ds):
    ds['v']  = compute_absolute_velocity(ds)
    ds['qp'] = compute_potential_vorticity(ds)
    return ds

#############
# Mean Fields
#############

def compute_mean_zonal_vorticity(ds):
    Qz = zonal_mean(ds.q)
    Qz.attrs['long_name'] = 'mean zonal vorticity'
    Qz.attrs['units'] = 's^-1'
    return Qz

def compute_mean_meridional_vorticity(ds):
    Qm = meridional_mean(ds.q)
    Qm.attrs['long_name'] = 'mean meridional vorticity'
    Qm.attrs['units'] = 's^-1'
    return Qm

def compute_mean_zonal_velocity(ds):
    Uz = zonal_mean(ds.ux)
    Uz.attrs['long_name'] = 'mean zonal velocity'
    Uz.attrs['units'] = 'm s^-1'
    return Uz

def compute_mean_meridional_velocity(ds):
    Um = meridional_mean(ds.uy)
    Um.attrs['long_name'] = 'mean meridional velocity'
    Um.attrs['units'] = 'm s^-1'
    return Um

def calc_mean_fields(ds):
    ds['Qz'] = compute_mean_zonal_vorticity(ds)
    ds['Qm']  = compute_mean_meridional_vorticity(ds)
    ds['Uz']  = compute_mean_zonal_velocity(ds)
    ds['Um']  = compute_mean_meridional_velocity(ds)
    return ds

##########
# Pipeline
##########

def calc_statistics(ds):
    ds = calc_fields(ds)
    ds = calc_densities(ds)
    ds = calc_indicators(ds)
    ds = calc_mean_fields(ds)
    return ds