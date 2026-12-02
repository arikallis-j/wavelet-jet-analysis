import numpy as np
import xarray as xr
import xrft

from .xwavelet import C_xi, fcwt2, cwt2



#############
# Mathematics
#############

def fft2(v, dim=['y', 'x']):
    vh = 1/(2*np.pi) * xrft.fft(v, dim=dim)
    vh = vh.assign_coords({
        'freq_x': 2 * np.pi * vh.freq_x,
        'freq_y': 2 * np.pi * vh.freq_y,
    }).rename({'freq_x': 'kx', 'freq_y': 'ky'})
    return vh

def ifft2(vh, dim=['ky', 'kx']):
    vh = vh.assign_coords({
        'kx': vh.kx / (2 * np.pi),
        'ky': vh.ky / (2 * np.pi),
    }).rename({'kx': 'freq_x', 'ky': 'freq_y'})
    lag_y, lag_x = vh.freq_y.attrs.get('direct_lag', 0.0), vh.freq_x.attrs.get('direct_lag', 0.0)
    v = (2*np.pi) * xrft.ifft(vh, dim=['freq_y', 'freq_x'], lag=[lag_y, lag_x]).real
    return v

def fwt2(v, da, dim=['y', 'x']):    
    x0, n_theta, n_morlet = da.attrs['x0'], da.attrs['n_theta'], da.attrs['n_morlet']
    c_xi = C_xi(x0, n_morlet=n_morlet)
    vt = (1 / np.sqrt(c_xi)) * fcwt2(v, da.s, dim=dim, x0=x0, ntheta=n_theta, n_morlet=n_morlet)
    vt = vt.assign_coords({
        's' : 2 * np.pi/vt.s,
    }).rename({'s': 'ks'}).isel(ks=slice(None, None, -1)).rename({'angle': 'theta'})
    return vt

def wt2(v, da, dim=['y', 'x']):    
    x0, n_theta = da.attrs['x0'], da.attrs['n_theta']
    n_morlet, n_img = da.attrs['n_morlet'], da.attrs['n_img']
    gamma_x, gamma_y = da.attrs['gamma']
    c_xi = C_xi(x0, n_morlet=n_morlet)
    vt = (1 / np.sqrt(c_xi)) * cwt2(v, da.s, dim=dim, x0=x0, ntheta=n_theta, gamma=(gamma_x, gamma_y), center=True, n_morlet=n_morlet, n_img=n_img)
    vt = vt.assign_coords({
        's' : 2 * np.pi/vt.s,
    }).rename({'s': 'ks'}).isel(ks=slice(None, None, -1)).rename({'angle': 'theta'})
    return vt

def rms(v, dim=['y', 'x']):
    rms_v = np.sqrt((v**2).mean(dim=dim))
    return rms_v

def zonal_mean(v, dims=['x']):
    vz = v.mean(dim=dims)
    return vz

def meridional_mean(v, dims=['y']):
    vm = v.mean(dim=dims)
    return vm

def radial_component_fast(vh, fftdim=['ky', 'kx'], nfactor=4):
    Vhr = xrft.isotropize(vh, fftdim=fftdim, nfactor=nfactor)
    Vhr = Vhr.rename({'freq_r': 'kr'})
    return Vhr

def radial_component(vh, fftdim=['ky', 'kx'], nfactor=4):
    kx = vh.kx.values
    ky = vh.ky.values
    KX, KY = np.meshgrid(kx, ky)
    KR = np.sqrt(KX**2 + KY**2)
    kr_max = int(np.min([np.abs(kx).max(), np.abs(ky).max()]))
    kr_bins = np.sqrt(2) * np.arange(0, kr_max+1).astype(float)
    
    results = []
    for kr in kr_bins:
        mask = (KR >= kr - 0.5*np.sqrt(2)) & (KR < kr + 0.5*np.sqrt(2))
        mask_da = xr.DataArray(mask, coords={'ky': ky, 'kx': kx}, dims=['ky', 'kx'])
        ring_mean = vh.where(mask_da).mean(dim=['ky', 'kx'])
        results.append(ring_mean * mask_da.values.sum() / np.sqrt(2))

    Vhr = xr.concat(results, dim=xr.DataArray(kr_bins, dims=['kr'], name='kr')).transpose(..., "kr")
    return Vhr

def zonal_component(vh, fftdim=['ky', 'kx']):
    Vhz = 2*np.pi * vh.sel(ky=0, method='nearest') * vh.kx.values
    return Vhz

def meridional_component(vh, fftdim=['ky', 'kx']):
    Vhm = 2*np.pi * vh.sel(kx=0, method='nearest') * vh.ky.values
    return Vhm

def gradient_x(v, dim=['x']):
    vh = xrft.fft(v, dim=dim)
    lag_x = vh.freq_x.attrs.get('direct_lag', 0.0)
    kx = 2 * np.pi * vh.freq_x
    gradx_vh = 1j * vh * kx
    gradx_v = xrft.ifft(gradx_vh, dim=['freq_x'], lag=[lag_x]).real
    gradx_v = gradx_v.assign_coords(v.coords).assign_attrs(v.attrs)
    return gradx_v

def gradient_y(v, dim=['y']):
    vh = xrft.fft(v, dim=dim)
    lag_y = vh.freq_y.attrs.get('direct_lag', 0.0)
    ky = 2 * np.pi * vh.freq_y
    grady_vh = 1j * vh * ky
    grady_v = xrft.ifft(grady_vh, dim=['freq_y'], lag=[lag_y]).real
    grady_v = grady_v.assign_coords(v.coords).assign_attrs(v.attrs)
    return grady_v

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
    vh = fft2(v, dim=dim)
    rh = 0.5 * (np.abs(vh)**2)
    return rh

def spectral_transfer(v, ux, uy, dim=['y', 'x']):
    gradx_v, grady_v = gradient(v, dim=dim)
    adv_v = ux * gradx_v.values +  uy * grady_v.values
    vh = fft2(v, dim=dim)
    adv_vh = fft2(adv_v, dim=dim)
    tauh = - np.real(np.conj(vh) * adv_vh)
    return tauh

def wavelet_density(v, da, dim=['y', 'x']):
    vh = fwt2(v, da, dim=dim)
    rh = 0.5 * (np.abs(vh)**2)
    return rh

def wavelet_transfer(v, ux, uy, da, dim=['y', 'x']):
    gradx_v, grady_v = gradient(v, dim=dim)
    adv_v = ux * gradx_v.values +  uy * grady_v.values
    vh = fwt2(v, da, dim=dim)
    adv_vh = fwt2(adv_v, da, dim=dim)
    tauh = - np.real(np.conj(vh) * adv_vh)
    return tauh