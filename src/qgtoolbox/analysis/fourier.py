import numpy as np
import xarray as xr
import xrft

from .mathematics import *

##########################
# Energy Spectra Densities
##########################

def compute_energy_spectral_density(ds, dim=['y', 'x']):
    L = 2*np.pi
    ehx = spectral_density(ds.ux, dim=dim)
    ehy = spectral_density(ds.uy, dim=dim)
    eh =  1/L**2 * (ehx + ehy)
    eh.attrs['long_name'] = 'energy spectral density'
    eh.attrs['units'] = 'm^2 s^-2 / m^-2'
    return eh

def compute_radial_energy_spectral_density(ds, fftdim=['ky', 'kx'], nfactor=4):
    Ehr = radial_component(ds.eh, fftdim=fftdim, nfactor=nfactor)
    Ehr.attrs['long_name'] = 'radial energy spectral density'
    Ehr.attrs['units'] = 'm^2 s^-2 / m^-1'
    return Ehr

def compute_zonal_energy_spectral_density(ds, fftdim=['ky', 'kx']):
    Ehz = zonal_component(ds.eh, fftdim=fftdim)
    Ehz.attrs['long_name'] = 'zonal energy spectral density'
    Ehz.attrs['units'] = 'm^2 s^-2 / m^-1'
    return Ehz

def compute_meridional_energy_spectral_density(ds, fftdim=['ky', 'kx']):
    Ehm = meridional_component(ds.eh, fftdim=fftdim)
    Ehm.attrs['long_name'] = 'meridional energy spectral density'
    Ehm.attrs['units'] = 'm^2 s^-2 / m^-1'
    return Ehm

def calc_energy_spectra(ds):
    ds['eh'] = compute_energy_spectral_density(ds)
    ds['Ehr'] = compute_radial_energy_spectral_density(ds)
    ds['Ehz'] = compute_zonal_energy_spectral_density(ds)
    ds['Ehm'] = compute_meridional_energy_spectral_density(ds)
    return ds

#############################
# Enstrophy Spectra Densities
#############################

def compute_enstrophy_spectral_density(ds, dim=['y', 'x']):
    L = 2*np.pi
    zh = 1/L**2 * spectral_density(ds.q, dim=dim)
    zh.attrs['long_name'] = 'enstrophy spectral density'
    zh.attrs['units'] = 's^-2 / m^-2'
    return zh

def compute_radial_enstrophy_spectral_density(ds, fftdim=['ky', 'kx'], nfactor=4):
    Zhr = radial_component(ds.zh, fftdim=fftdim, nfactor=nfactor)
    Zhr.attrs['long_name'] = 'radial enstrophy spectral density'
    Zhr.attrs['units'] = 's^-2 / m^-1'
    return Zhr

def compute_zonal_enstrophy_spectral_density(ds, fftdim=['ky', 'kx']):
    Zhz = zonal_component(ds.zh, fftdim=fftdim)
    Zhz.attrs['long_name'] = 'zonal enstrophy spectral density'
    Zhz.attrs['units'] = 's^-2 / m^-1'
    return Zhz

def compute_meridional_enstrophy_spectral_density(ds, fftdim=['ky', 'kx']):
    Zhm = meridional_component(ds.zh, fftdim=fftdim)
    Zhm.attrs['long_name'] = 'meridional enstrophy spectral density'
    Zhm.attrs['units'] = 's^-2 / m^-1'
    return Zhm

def calc_enstrophy_spectra(ds):
    ds['zh'] = compute_enstrophy_spectral_density(ds)
    ds['Zhr'] = compute_radial_enstrophy_spectral_density(ds)
    ds['Zhz'] = compute_zonal_enstrophy_spectral_density(ds)
    ds['Zhm'] = compute_meridional_enstrophy_spectral_density(ds)
    return ds

#################
# Energy Transfer
#################

def compute_energy_spectral_transfer(ds, dim=['y', 'x']):
    L = 2*np.pi
    epshx = spectral_transfer(ds.ux, ds.ux, ds.uy, dim=['y', 'x'])
    epshy = spectral_transfer(ds.uy, ds.ux, ds.uy, dim=['y', 'x'])
    epsh = 1/L**2 * (epshx + epshy)
    epsh.attrs['long_name'] = 'energy spectral transfer'
    epsh.attrs['units'] = 'm^2 s^-2 / (s m^-2)'
    return epsh

def compute_radial_energy_spectral_transfer(ds, fftdim=['ky', 'kx'], nfactor=4):
    Epshr = radial_component(ds.epsh, fftdim=fftdim, nfactor=nfactor)
    Epshr.attrs['long_name'] = 'radial energy spectral transfer'
    Epshr.attrs['units'] = 'm^2 s^-2 / (s m^-1)'
    return Epshr

def compute_zonal_energy_spectral_transfer(ds, fftdim=['ky', 'kx']):
    Epshz = zonal_component(ds.epsh, fftdim=fftdim)
    Epshz.attrs['long_name'] = 'zonal energy spectral transfer'
    Epshz.attrs['units'] = 'm^2 s^-2 / (s m^-1)'
    return Epshz

def compute_meridional_energy_spectral_transfer(ds, fftdim=['ky', 'kx']):
    Epshm = meridional_component(ds.epsh, fftdim=fftdim)
    Epshm.attrs['long_name'] = 'meridional energy spectral transfer'
    Epshm.attrs['units'] = 'm^2 s^-2 / (s m^-1)'
    return Epshm

def calc_energy_transfer(ds):
    ds['epsh'] = compute_energy_spectral_transfer(ds)
    ds['Epshr'] = compute_radial_energy_spectral_transfer(ds)
    ds['Epshz'] = compute_zonal_energy_spectral_transfer(ds)
    ds['Epshm'] = compute_meridional_energy_spectral_transfer(ds)
    return ds

####################
# Enstrophy Transfer
####################

def compute_enstrophy_spectral_transfer(ds, dim=['y', 'x']):
    L = 2*np.pi
    etah = 1/L**2  * spectral_transfer(ds.q, ds.ux, ds.uy, dim=['y', 'x'])
    etah.attrs['long_name'] = 'enstrophy spectral transfer'
    etah.attrs['units'] = 's^-2 / (s m^-2)'
    return etah

def compute_radial_enstrophy_spectral_transfer(ds, fftdim=['ky', 'kx'], nfactor=4):
    Etahr = radial_component(ds.etah, fftdim=fftdim, nfactor=nfactor)
    Etahr.attrs['long_name'] = 'radial enstrophy spectral transfer'
    Etahr.attrs['units'] = 's^-2 / (s m^-1)'
    return Etahr

def compute_zonal_enstrophy_spectral_transfer(ds, fftdim=['ky', 'kx']):
    Etahz = zonal_component(ds.etah, fftdim=fftdim)
    Etahz.attrs['long_name'] = 'zonal enstrophy spectral transfer'
    Etahz.attrs['units'] = 's^-2 / (s m^-1)'
    return Etahz

def compute_meridional_enstrophy_spectral_transfer(ds, fftdim=['ky', 'kx']):
    Etahm = meridional_component(ds.etah, fftdim=fftdim)
    Etahm.attrs['long_name'] = 'meridional enstrophy spectral transfer'
    Etahm.attrs['units'] = 's^-2 / (s m^-1)'
    return Etahm

def calc_enstrophy_transfer(ds):
    ds['etah'] = compute_enstrophy_spectral_transfer(ds)
    ds['Etahr'] = compute_radial_enstrophy_spectral_transfer(ds)
    ds['Etahz'] = compute_zonal_enstrophy_spectral_transfer(ds)
    ds['Etahm'] = compute_meridional_enstrophy_spectral_transfer(ds)
    return ds

##########
# Pipeline
##########

def calc_fourier(ds):
    ds = calc_energy_spectra(ds)
    ds = calc_enstrophy_spectra(ds)
    ds = calc_energy_transfer(ds)
    ds = calc_enstrophy_transfer(ds)
    return ds


#######################
# Energy Spectra Fields
#######################

def compute_energy_spectral_field(ds, dim=['y', 'x']):
    ehx = spectral_density(ds.ux, dim=dim)
    ehy = spectral_density(ds.uy, dim=dim)
    eh = ehx + ehy
    eh.attrs['long_name'] = 'energy spectral field'
    eh.attrs['units'] = 'm^2 s^-2 / m^-4'
    return eh

def compute_radial_energy_spectral_field(ds, fftdim=['ky', 'kx'], nfactor=4):
    Ehr = radial_component(ds.eh, fftdim=fftdim, nfactor=nfactor)
    Ehr.attrs['long_name'] = 'radial energy spectral field'
    Ehr.attrs['units'] = 'm^2 s^-2 / m^-3'
    return Ehr

def compute_zonal_energy_spectral_field(ds, fftdim=['ky', 'kx']):
    Ehz = zonal_component(ds.eh, fftdim=fftdim)
    Ehz.attrs['long_name'] = 'zonal energy spectral field'
    Ehz.attrs['units'] = 'm^2 s^-2 / m^-3'
    return Ehz

def compute_meridional_energy_spectral_field(ds, fftdim=['ky', 'kx']):
    Ehm = meridional_component(ds.eh, fftdim=fftdim)
    Ehm.attrs['long_name'] = 'meridional energy spectral field'
    Ehm.attrs['units'] = 'm^2 s^-2 / m^-3'
    return Ehm


##########################
# Enstrophy Spectra Fields
##########################

def compute_enstrophy_spectral_field(ds, dim=['y', 'x']):
    zh = spectral_density(ds.q, dim=dim)
    zh.attrs['long_name'] = 'enstrophy spectral field'
    zh.attrs['units'] = 's^-2 / m^-4'
    return zh

def compute_radial_enstrophy_spectral_field(ds, fftdim=['ky', 'kx'], nfactor=4):
    Zhr = radial_component(ds.zh, fftdim=fftdim, nfactor=nfactor)
    Zhr.attrs['long_name'] = 'radial enstrophy spectral field'
    Zhr.attrs['units'] = 's^-2 / m^-3'
    return Zhr

def compute_zonal_enstrophy_spectral_field(ds, fftdim=['ky', 'kx']):
    Zhz = zonal_component(ds.zh, fftdim=fftdim)
    Zhz.attrs['long_name'] = 'zonal enstrophy spectral field'
    Zhz.attrs['units'] = 's^-2 / m^-3'
    return Zhz

def compute_meridional_enstrophy_spectral_field(ds, fftdim=['ky', 'kx']):
    Zhm = meridional_component(ds.zh, fftdim=fftdim)
    Zhm.attrs['long_name'] = 'meridional enstrophy spectral field'
    Zhm.attrs['units'] = 's^-2 / m^-3'
    return Zhm
