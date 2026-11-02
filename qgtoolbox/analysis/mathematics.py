import numpy as np
import xarray as xr
import xrft

#############
# Mathematics
#############

def rms(v, dim=['y', 'x']):
    rms_v = np.sqrt((v**2).mean(dim=dim))
    return rms_v

def zonal_mean(v, dims=['x']):
    vz = v.mean(dim=dims)
    return vz

def meridional_mean(v, dims=['y']):
    vm = v.mean(dim=dims)
    return vm

def radial_component(vh, fftdim=['ky', 'kx'], nfactor=4):
    Vhr = xrft.isotropize(vh, fftdim=fftdim, nfactor=nfactor)
    Vhr = Vhr.rename({'freq_r': 'kr'})
    return Vhr

def zonal_component(vh, fftdim=['ky', 'kx']):
    Vhz = 2*np.pi * vh.sel(ky=0, method='nearest') * vh.ky.values
    return Vhz

def meridional_component(vh, fftdim=['ky', 'kx']):
    Vhm = 2*np.pi * vh.sel(kx=0, method='nearest') * vh.ky.values
    return Vhm

def gradient(v, dim=['y', 'x']):
    vh = xrft.fft(v, dim=dim)
    lag_y, lag_x = vh.freq_y.attrs.get('direct_lag', 0.0),  vh.freq_x.attrs.get('direct_lag', 0.0)
    kx, ky = 2 * np.pi * vh.freq_x, 2 * np.pi * vh.freq_y
    gradx_vh = 1j * vh * kx
    grady_vh = 1j * vh * ky 
    gradx_v = xrft.ifft(gradx_vh, dim=['freq_y', 'freq_x'], lag=[lag_y, lag_x]).real
    grady_v = xrft.ifft(grady_vh, dim=['freq_y', 'freq_x'], lag=[lag_y, lag_x]).real
    gradx_v, grady_v = gradx_v.assign_coords(v.coords).assign_attrs(v.attrs), grady_v.assign_coords(v.coords).assign_attrs(v.attrs)
    return gradx_v, grady_v

def laplasian(v, dim=['y', 'x']):
    vh = xrft.fft(v, dim=dim)
    lag_y, lag_x = vh.freq_y.attrs.get('direct_lag', 0.0),  vh.freq_x.attrs.get('direct_lag', 0.0)
    kx, ky = 2 * np.pi * vh.freq_x, 2 * np.pi * vh.freq_y
    k2 = kx**2 + ky**2
    lapl_vh = - vh * k2
    lapl_v = xrft.ifft(lapl_vh, dim=['freq_y', 'freq_x'], lag=[lag_y, lag_x]).real
    lapl_v = lapl_v.assign_coords(v.coords).assign_attrs(v.attrs)
    return lapl_v

def inv_laplasian(lapl_v, dim=['y', 'x']):
    lapl_vh = xrft.fft(lapl_v, dim=dim)
    lag_y, lag_x = lapl_vh.freq_y.attrs.get('direct_lag', 0.0), lapl_vh.freq_x.attrs.get('direct_lag', 0.0)
    kx, ky = 2 * np.pi * lapl_vh.freq_x, 2 * np.pi * lapl_vh.freq_y
    k2 = kx**2 + ky**2
    nonzero = k2 > 0
    k2_safe = xr.where(nonzero, k2, 1.0)
    inv_k2 = xr.where(nonzero, 1.0 / k2_safe, 0.0)
    vh = - lapl_vh * inv_k2
    v = xrft.ifft(vh, dim=['freq_y', 'freq_x'], lag=[lag_y, lag_x]).real
    v = v.assign_coords(lapl_v.coords).assign_attrs(lapl_v.attrs)
    return v

def spectral_density(v, dim=['y', 'x']):
    vh = xrft.fft(v, dim=dim)
    rh = 0.5 * (np.abs(vh)**2)
    rh = rh.assign_coords({
        'freq_x': 2 * np.pi * rh.freq_x,
        'freq_y': 2 * np.pi * rh.freq_y,
    }).rename({'freq_x': 'kx', 'freq_y': 'ky'})
    return rh

def spectral_transfer(v, ux, uy, dim=['y', 'x']):
    gradx_v, grady_v = gradient(v, dim=dim)
    adv_v = ux * gradx_v.values +  uy * grady_v.values
    vh = xrft.fft(v, dim=dim)
    adv_vh = xrft.fft(adv_v, dim=dim)
    tauh = - np.real(np.conj(vh) * adv_vh)
    tauh = tauh.assign_coords({
        'freq_x': 2 * np.pi * tauh.freq_x,
        'freq_y': 2 * np.pi * tauh.freq_y,
    }).rename({'freq_x': 'kx', 'freq_y': 'ky'})
    return tauh

