import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches

from matplotlib.colors import LogNorm, Normalize
from scipy.signal import find_peaks
from .colors import *

########
# Fields
########

def plot_relative_vorticity(ds, axis, time=-1, cmap='cmo.curl', levels=50):
    x = ds.x.values
    y = ds.y.values
    q = ds.q.isel(time=time).values
    Q = np.abs(ds.q).max().values
    scale = np.linspace(-Q, +Q, levels)
    cf = axis.contourf(x, y, q, cmap=cmap, levels=scale)
    axis.set_title(f'Relative Vorticity $q$ | $Q = {Q:.1e}$')
    axis.set_xlabel('X')
    axis.set_ylabel('Y')
    return cf

def plot_zonal_velocity(ds, axis, time=-1, cmap='cmo.balance', levels=50):
    x = ds.x.values
    y = ds.y.values
    ux = ds.ux.isel(time=time).values
    Ux = np.abs(ds.ux).max().values
    scale = np.linspace(-Ux, +Ux, levels)
    cf = axis.contourf(x, y, ux, cmap=cmap, levels=scale)
    axis.set_title(f'Zonal Velocity $u_x$, | $U_x = {Ux:.1e}$')
    axis.set_xlabel('X')
    axis.set_ylabel('Y')
    return cf

def plot_meridional_velocity(ds, axis, time=-1, cmap='cmo.balance', levels=50):
    x = ds.x.values
    y = ds.y.values
    uy = ds.uy.isel(time=time).values
    Uy = np.abs(ds.uy).max().values
    scale = np.linspace(-Uy, +Uy, levels)
    cf = axis.contourf(x, y, uy, cmap=cmap, levels=scale)
    axis.set_title(f'Meridional Velocity $u_y$, | $U_y = {Uy:.1e}$')
    axis.set_xlabel('X')
    axis.set_ylabel('Y')
    return cf

def plot_stream_function(ds, axis, time=-1, cmap='cmo.delta', levels=50):
    x = ds.x.values
    y = ds.y.values
    p = ds.p.isel(time=time).values
    P = np.abs(ds.p).max().values
    scale = np.linspace(-P, +P, levels)
    cf = axis.contourf(x, y, p, cmap=cmap, levels=scale)
    axis.set_title(f'Stream Function $\\psi$ | $\\Psi = {P:.1e}$')
    axis.set_xlabel('X')
    axis.set_ylabel('Y')
    return cf

###########
# Densities
###########

def plot_energy_density(ds, axis, time=-1, cmap='cmo.dense', logmin=-6, logmax=0):
    x = ds.x.values
    y = ds.y.values
    e = ds.e.isel(time=time).values
    E = np.abs(ds.e).max().values
    norm = LogNorm(vmin=10**(logmin) * E, vmax=10**(logmax) * E)
    mesh = axis.pcolormesh(x, y, e, cmap=cmap, norm=norm)
    axis.set_title('Energy Density $E_{xy}$' +f' | $E = {E:.1e}$')
    axis.set_xlabel('X')
    axis.set_ylabel('Y')
    return mesh
    
def plot_enstrophy_density(ds, axis, time=-1, cmap='cmo.deep', logmin=-6, logmax=0):
    x = ds.x.values
    y = ds.y.values
    z = ds.z.isel(time=time).values
    Z = np.abs(ds.z).max().values
    norm = LogNorm(vmin=10**(logmin) * Z, vmax=10**(logmax) * Z)
    mesh = axis.pcolormesh(x, y, z, cmap=cmap, norm=norm)
    axis.set_title('Enstrophy Density $Z_{xy}$' + f' | $Z = {Z:.1e}$')
    axis.set_xlabel('X')
    axis.set_ylabel('Y')
    return mesh

############
# Indicators
############

def plot_absolute_velocity(ds, axis, time=-1, cmap='cmo.speed', levels=50):
    x = ds.x.values
    y = ds.y.values
    v = ds.v.isel(time=time).values
    V = np.abs(ds.v).max().values
    scale = np.linspace(0, +V, levels)
    cf = axis.contourf(x, y, v, cmap=cmap, levels=scale)
    axis.set_title(f'Absolute Velocity $v$ | $V = {V:.1e}$')
    axis.set_xlabel('X')
    axis.set_ylabel('Y')
    return cf

def plot_potential_vorticity(ds, axis, time=-1, cmap='cmo.curl', levels=50):
    x = ds.x.values
    y = ds.y.values
    qp = ds.qp.isel(time=time).values
    Qp = np.abs(ds.qp).max().values
    scale = np.linspace(-Qp, +Qp, levels)
    cf = axis.contourf(x, y, qp, cmap=cmap, levels=scale)
    axis.set_title(f'Potential Vorticity $q_p$ | $Q_p = {Qp:.1e}$')
    axis.set_xlabel('X')
    axis.set_ylabel('Y')
    return cf

#############
# Mean Fields
#############

def plot_average_zonal_vorticity(ds, axis, time=-1):
    x = ds.x.values
    y = ds.y.values
    qz = ds.Qz.isel(time=time).values
    Qz = np.abs(ds.Qz).max().values
    plot = axis.plot(qz, y, color='black', lw=0.5)
    axis.fill_betweenx(y, 0, qz, where=(qz > 0), color='red', alpha=0.5)
    axis.fill_betweenx(y, 0, qz, where=(qz < 0), color='green', alpha=0.5)
    axis.axvline(0.0, color='black', linestyle='--', label='zero')
    axis.set_title(f'Average zonal vorticity $q_z$ | $Q_z = {Qz:.1e}$')
    axis.set_xlabel('$q_z$')
    axis.set_ylabel('Y')
    axis.set_xlim(-Qz, Qz)
    axis.set_ylim(0, 2*np.pi)
    return plot

def plot_average_meridional_vorticity(ds, axis, time=-1):
    x = ds.x.values
    y = ds.y.values
    qm = ds.Qm.isel(time=time).values
    Qm = np.abs(ds.Qm).max().values
    plot = axis.plot(x, qm, color='black', lw=0.5)
    axis._fill_between_x_or_y("x", x, 0, qm, where=(qm > 0), color='red', alpha=0.5)
    axis._fill_between_x_or_y("x", x, 0, qm, where=(qm < 0), color='green', alpha=0.5)
    axis.axvline(0.0, color='black', linestyle='--', label='zero')
    axis.set_title(f'Average meridional vorticity $q_m$ | $Q_m = {Qm:.1e}$')
    axis.set_xlabel('X')
    axis.set_ylabel('$q_m$')
    axis.set_xlim(0, 2*np.pi)
    axis.set_ylim(-Qm, Qm)
    return plot

def plot_average_zonal_velocity(ds, axis, time=-1):
    x = ds.x.values
    y = ds.y.values
    uz = ds.Uz.isel(time=time).values
    Uz = np.abs(ds.Uz).max().values
    plot = axis.plot(uz, y, color='black', lw=0.5)
    axis.fill_betweenx(y, 0, uz, where=(uz > 0), color='red', alpha=0.5)
    axis.fill_betweenx(y, 0, uz, where=(uz < 0), color='blue', alpha=0.5)
    axis.axvline(0.0, color='black', linestyle='--', label='zero')
    axis.set_title(f'Average zonal velocity $u_z$ | $U_z = {Uz:.1e}$')
    axis.set_xlabel('$u_z$')
    axis.set_ylabel('Y')
    axis.set_xlim(-Uz, Uz)
    axis.set_ylim(0, 2*np.pi)
    return plot

def plot_average_meridional_velocity(ds, axis, time=-1):
    x = ds.x.values
    y = ds.y.values
    um = ds.Um.isel(time=time).values
    Um = np.abs(ds.Um).max().values
    plot = axis.plot(x, um, color='black', lw=0.5)
    axis._fill_between_x_or_y("x", x, 0, um, where=(um > 0), color='red', alpha=0.5)
    axis._fill_between_x_or_y("x", x, 0, um, where=(um < 0), color='blue', alpha=0.5)
    axis.axvline(0.0, color='black', linestyle='--', label='zero')
    axis.set_title(f'Average meridional velocity $u_m$ | $U_m = {Um:.1e}$')
    axis.set_xlabel('X')
    axis.set_ylabel('$u_m$')
    axis.set_xlim(0, 2*np.pi)
    axis.set_ylim(-Um, Um)
    return plot

############################
# Energy & Enstrophy Spectra
############################

def plot_energy_spectral_density(ds, axis, time=-1, cmap='cmo.dense', logmin=-6, logmax=0):
    k_nu = 1/3 * ds.attrs['grid.n_grid']
    k_f = ds.attrs['model.kf']
    kx = ds.kx.values
    ky = ds.ky.values
    eh = ds.eh.isel(time=time).values
    Eh = np.abs(ds.eh).max().values 
    norm = LogNorm(vmin=10**(logmin) * Eh, vmax=10**(logmax) * Eh)
    mesh = axis.pcolormesh(kx, ky, eh, cmap=cmap, norm=norm)
    axis.set_title('Energy Spectral Density $\\hat E_{xy}$' + f' | $ \\hat E = {Eh:.1e}$')
    axis.add_patch(patches.Circle((0, 0), radius=k_f,  edgecolor='yellow', facecolor='none', linestyle='--', label='forcing'))
    axis.add_patch(patches.Circle((0, 0), radius=k_nu, edgecolor='green', facecolor='none', linestyle='--', label='viscosity'))
    axis.set_xlabel('$K_x$')
    axis.set_ylabel('$K_y$')
    axis.set_xlim(-k_nu*1.2, k_nu*1.2)
    axis.set_ylim(-k_nu*1.2, k_nu*1.2)
    axis.legend()
    return mesh

def plot_enstrophy_spectral_density(ds, axis, time=-1, cmap='cmo.deep', logmin=-6, logmax=0):
    k_nu = 1/3 * ds.attrs['grid.n_grid']
    k_f = ds.attrs['model.kf']
    kx = ds.kx.values
    ky = ds.ky.values
    zh = ds.zh.isel(time=time).values
    Zh = np.abs(ds.zh).max().values 
    norm = LogNorm(vmin=10**(logmin) * Zh, vmax=10**(logmax) * Zh)
    mesh = axis.pcolormesh(kx, ky, zh, cmap=cmap, norm=norm)
    axis.set_title('Enstrophy Spectral Density $\\hat Z_{xy}$' + f' | $ \\hat Z = {Zh:.1e}$')
    axis.add_patch(patches.Circle((0, 0), radius=k_f,  edgecolor='yellow', facecolor='none', linestyle='--', label='forcing'))
    axis.add_patch(patches.Circle((0, 0), radius=k_nu, edgecolor='green', facecolor='none', linestyle='--', label='viscosity'))
    axis.set_xlabel('$K_x$')
    axis.set_ylabel('$K_y$')
    axis.set_xlim(-k_nu*1.2, k_nu*1.2)
    axis.set_ylim(-k_nu*1.2, k_nu*1.2)
    axis.legend()
    return mesh

def plot_directional_energy_spectral_density(ds, axis, time=-1, logmin=-8, logmax=1, relpeak = 0.7, local=False):
    k_nu = 1/3 * ds.attrs['grid.n_grid']
    k_f = ds.attrs['model.kf']
    kx = ds.kx.values
    ky = ds.ky.values
    kr = ds.kr.values
    Ehr = ds.Ehr.isel(time=time).values
    EEhr = np.abs(ds.Ehr).max().values
    cutoff_m5 = np.logical_and(kx>=k_f, kx<k_nu)
    cutoff_m5p3 = np.logical_and(kx<=k_f, kx>=1.0)
    km5 = (kx[cutoff_m5]/k_f)**(-5)
    km5p3 = (kx[cutoff_m5p3]/k_f)**(-5/3) 
    loglog = axis.loglog(kr, Ehr, color='black', label='radial')
    if local:
        Ehz = ds.Ehz.isel(time=time).values
        Ehm = ds.Ehm.isel(time=time).values
        EEhz = np.abs(ds.Ehz).max().values
        EEhm = np.abs(ds.Ehm).max().values

        EEh = np.max([EEhr, EEhm, EEhz])
        Ef = Ehz[np.argmin(np.abs(kx - k_f))] 
        loglog = axis.loglog(ky, Ehm, color=BLUE, label='meridional')
        loglog = axis.loglog(kx, Ehz, color=RED, label='zonal')
        axis.axvline(k_f, color=YELLOW, linestyle='--', label='forcing')
        loglog = axis.loglog(kx[cutoff_m5p3], relpeak * Ef*km5p3, color=YELLOW, label='k^-5/3')
        axis.axvline(k_nu, color=GREEN, linestyle='--', label='viscosity')
        loglog = axis.loglog(kx[cutoff_m5], relpeak * Ef*km5, color=GREEN, label='k^-5')
    else:
        EEh = EEhr
        Ef = Ehr[np.argmin(np.abs(kr - k_f))]
        axis.axvline(k_f, color=YELLOW, linestyle='--', label='forcing')
        loglog = axis.loglog(kx[cutoff_m5p3], relpeak * Ef*km5p3, color=YELLOW, label='k^-5/3')
        axis.axvline(k_nu, color=GREEN, linestyle='--', label='viscosity')
        loglog = axis.loglog(kx[cutoff_m5], relpeak * Ef*km5, color=GREEN, label='k^-5')

    axis.set_title('Directional Energy Spectral Density $\\hat E_{D}$' + f' | $ \\hat E = {EEh:.1e}$')
    axis.set_xlabel('k')
    axis.set_ylabel('E(k)')
    axis.set_ylim(EEh * 10**(logmin), EEh * 10**(logmax))
    axis.grid(True)
    axis.legend()
    return loglog

def plot_directional_enstrophy_spectral_density(ds, axis, time=-1, logmin=-4, logmax=1, relpeak=0.7, local=False):
    k_nu = 1/3 * ds.attrs['grid.n_grid']
    k_f = ds.attrs['model.kf']
    kx = ds.kx.values
    ky = ds.ky.values
    kr = ds.kr.values
    Zhr = ds.Zhr.isel(time=time).values
    ZZhr = np.abs(ds.Zhr).max().values
    cutoff_m5 = np.logical_and(kx>=k_f, kx<k_nu)
    cutoff_m5p3 = np.logical_and(kx<=k_f, kx>=1.0)
    km5 = (kx[cutoff_m5]/k_f)**(-3)
    km5p3 = (kx[cutoff_m5p3]/k_f)**(1/3) 
    loglog = axis.loglog(kr, Zhr, color='black', label='radial')
    if local:
        Zhz = ds.Zhz.isel(time=time).values
        Zhm = ds.Zhm.isel(time=time).values
        ZZhz = np.abs(ds.Zhz).max().values
        ZZhm = np.abs(ds.Zhm).max().values

        ZZh = np.max([ZZhr, ZZhz, ZZhm])
        Zf = Zhz[np.argmin(np.abs(kx - k_f))]
        loglog = axis.loglog(ky, Zhm, color=BLUE, label='meridional')
        loglog = axis.loglog(kx, Zhz, color=RED, label='zonal')
        axis.axvline(k_f, color=YELLOW, linestyle='--', label='forcing')
        loglog = axis.loglog(kx[cutoff_m5p3], relpeak * Zf*km5p3, color=YELLOW, label='k^1/3')
        axis.axvline(k_nu, color=GREEN, linestyle='--', label='viscosity')
        loglog = axis.loglog(kx[cutoff_m5], relpeak * Zf*km5, color=GREEN, label='k^-3')
    else:
        ZZh = ZZhr
        Zf = Zhr[np.argmin(np.abs(kr - k_f))]
        axis.axvline(k_f, color=YELLOW, linestyle='--', label='forcing')
        loglog = axis.loglog(kx[cutoff_m5p3], relpeak * Zf*km5p3, color=YELLOW, label='k^1/3')
        axis.axvline(k_nu, color=GREEN, linestyle='--', label='viscosity')
        loglog = axis.loglog(kx[cutoff_m5], relpeak * Zf*km5, color=GREEN, label='k^-3')

    axis.set_title('Directional Enstrophy Spectral Density $\\hat Z_{D}$' + f' | $ \\hat Z = {ZZh:.1e}$')
    axis.set_xlabel('k')
    axis.set_ylabel('Z(k)')
    axis.set_ylim(ZZh * 10**(logmin), ZZh * 10**(logmax))
    axis.grid(True)
    axis.legend()
    return loglog

#############################
# Energy & Enstrophy Transfer
#############################

def plot_energy_spectral_transfer(ds, axis, time=-1, cmap='cmo.balance', logmax=0):
    k_nu = 1/3 * ds.attrs['grid.n_grid']
    k_f = ds.attrs['model.kf']
    kx = ds.kx.values
    ky = ds.ky.values
    epsh = ds.epsh.isel(time=time).values
    Epsh = np.abs(ds.epsh).max().values 
    norm = Normalize(vmin=-10**(logmax) * Epsh, vmax=10**(logmax) * Epsh)
    mesh = axis.pcolormesh(kx, ky, epsh, cmap=cmap, norm=norm)
    axis.set_title('Energy Spectral Transfer $\\hat \\varepsilon_{xy}$' + f' | $ \\hat \\varepsilon = {Epsh:.1e}$')
    axis.add_patch(patches.Circle((0, 0), radius=k_f,  edgecolor='yellow', facecolor='none', linestyle='--', label='forcing'))
    axis.add_patch(patches.Circle((0, 0), radius=k_nu, edgecolor='green', facecolor='none', linestyle='--', label='viscosity'))
    axis.set_xlabel('$K_x$')
    axis.set_ylabel('$K_y$')
    axis.set_xlim(-k_nu*1.2, k_nu*1.2)
    axis.set_ylim(-k_nu*1.2, k_nu*1.2)
    axis.legend()
    return mesh

def plot_enstrophy_spectral_transfer(ds, axis, time=-1, cmap='cmo.curl', logmax=0):
    k_nu = 1/3 * ds.attrs['grid.n_grid']
    k_f = ds.attrs['model.kf']
    kx = ds.kx.values
    ky = ds.ky.values
    etah = ds.etah.isel(time=time).values
    Etah = np.abs(ds.etah).max().values
    norm = Normalize(vmin=-10**(logmax) * Etah, vmax=10**(logmax) * Etah)
    mesh = axis.pcolormesh(kx, ky, etah, cmap=cmap, norm=norm)
    axis.set_title('Enstrophy Spectral Transfer $\\hat \\eta_{xy}$' + f' | $ \\hat \\eta = {Etah:.1e}$')
    axis.add_patch(patches.Circle((0, 0), radius=k_f,  edgecolor='yellow', facecolor='none', linestyle='--', label='forcing'))
    axis.add_patch(patches.Circle((0, 0), radius=k_nu, edgecolor='green', facecolor='none', linestyle='--', label='viscosity'))
    axis.set_xlabel('$K_x$')
    axis.set_ylabel('$K_y$')
    axis.set_xlim(-k_nu*1.2, k_nu*1.2)
    axis.set_ylim(-k_nu*1.2, k_nu*1.2)
    axis.legend()
    return mesh

def plot_directional_energy_spectral_transfer(ds, axis, time=-1, logmax=1, local=False):
    k_nu = 1/3 * ds.attrs['grid.n_grid']
    k_f = ds.attrs['model.kf']
    kx = ds.kx.values
    ky = ds.ky.values
    kr = ds.kr.values
    Epshr = ds.Epshr.isel(time=time).values
    EEpshr = np.abs(ds.Epshr).max().values
    loglog = axis.plot(kr, Epshr, color='black', label='radial')
    if local:
        Epshz = ds.Epshz.isel(time=time).values
        Epshm = ds.Epshm.isel(time=time).values
        EEpshz = np.abs(ds.Epshz).max().values
        EEpshm = np.abs(ds.Epshm).max().values
        loglog = axis.plot(ky, Epshm, color=BLUE, label='meridional')
        loglog = axis.plot(kx, Epshz, color=RED, label='zonal')
        EEpsh = np.max([EEpshr, EEpshm, EEpshz])
    else:
        EEpsh = EEpshr
    
    axis.axvline(k_f, color=YELLOW, linestyle='--', label='forcing')
    axis.axvline(k_nu, color=GREEN, linestyle='--', label='viscosity')

    axis.set_title('Directional Energy Spectral Transfer $\\hat \\varepsilon_{D}$' + f' | $ \\hat \\varepsilon = {EEpsh:.1e}$')
    axis.set_xlabel('k')
    axis.set_ylabel('$\\varepsilon(k)$')
    axis.set_xscale('log')
    axis.set_ylim(- EEpsh * 10**(logmax), EEpsh * 10**(logmax))
    axis.grid(True)
    axis.legend()
    return loglog


def plot_directional_enstrophy_spectral_transfer(ds, axis, time=-1, logmax=1, local=False):
    k_nu = 1/3 * ds.attrs['grid.n_grid']
    k_f = ds.attrs['model.kf']
    kx = ds.kx.values
    ky = ds.ky.values
    kr = ds.kr.values
    Etahr = ds.Etahr.isel(time=time).values
    EEtahr = np.abs(ds.Etahr).max().values
    loglog = axis.plot(kr, Etahr, color='black', label='radial')
    if local:
        Etahz = ds.Etahz.isel(time=time).values
        Etahm = ds.Etahm.isel(time=time).values
        EEtahz = np.abs(ds.Etahz).max().values
        EEtahm = np.abs(ds.Etahm).max().values
        loglog = axis.plot(ky, Etahm, color=BLUE, label='meridional')
        loglog = axis.plot(kx, Etahz, color=RED, label='zonal')
        EEtah = np.max([EEtahr, EEtahm, EEtahz])
    else:
        EEtah = EEtahr
    
    axis.axvline(k_f, color=YELLOW, linestyle='--', label='forcing')
    axis.axvline(k_nu, color=GREEN, linestyle='--', label='viscosity')

    axis.set_title('Directional Enstrophy Spectral Transfer $\\hat \\eta_{D}$' + f' | $ \\hat \\eta = {EEtah:.1e}$')
    axis.set_xlabel('k')
    axis.set_ylabel('$\\eta(k)$')
    axis.set_xscale('log')
    axis.set_ylim(- EEtah * 10**(logmax), EEtah * 10**(logmax))
    axis.grid(True)
    axis.legend()
    return loglog

def plot_directional_energy_spectral_flux(ds, axis, time=-1, logmax=1, local=False):
    k_nu = 1/3 * ds.attrs['grid.n_grid']
    k_f = ds.attrs['model.kf']
    kx = ds.kx.values
    ky = ds.ky.values
    kr = ds.kr.values
    Phihr = ds.Epshr.isel(kr=slice(None, None, -1)).cumsum("kr").isel(kr=slice(None, None, -1))
    Epshr = Phihr.isel(time=time).values
    EEpshr = np.abs(Phihr).max().values
    loglog = axis.plot(kr, Epshr, color='black', label='radial')
    if local:
        Phihz = ds.Epshz.isel(kx=slice(None, None, -1)).cumsum("kx").isel(kx=slice(None, None, -1))
        Phihm = ds.Epshm.isel(ky=slice(None, None, -1)).cumsum("ky").isel(ky=slice(None, None, -1))
        Epshz = Phihz.isel(time=time).values
        Epshm = Phihm.isel(time=time).values
        EEpshz = np.abs(Phihz).max().values
        EEpshm = np.abs(Phihm).max().values
        loglog = axis.plot(ky, Epshm, color=BLUE, label='meridional')
        loglog = axis.plot(kx, Epshz, color=RED, label='zonal')
        EEpsh = np.max([EEpshr, EEpshm, EEpshz])
    else:
        EEpsh = EEpshr
    
    axis.axvline(k_f, color=YELLOW, linestyle='--', label='forcing')
    axis.axvline(k_nu, color=GREEN, linestyle='--', label='viscosity')

    axis.set_title('Directional Energy Spectral Flux $\\hat \\varphi_{D}$' + f' | $ \\hat \\varphi = {EEpsh:.1e}$')
    axis.set_xlabel('k')
    axis.set_ylabel('$\\varphi(k)$')
    axis.set_xscale('log')
    axis.set_ylim(- EEpsh * 10**(logmax), EEpsh * 10**(logmax))
    axis.grid(True)
    axis.legend()
    return loglog
    
def plot_directional_enstrophy_spectral_flux(ds, axis, time=-1, logmax=1, local=False):
    k_nu = 1/3 * ds.attrs['grid.n_grid']
    k_f = ds.attrs['model.kf']
    kx = ds.kx.values
    ky = ds.ky.values
    kr = ds.kr.values
    Phihr = ds.Etahr.isel(kr=slice(None, None, -1)).cumsum("kr").isel(kr=slice(None, None, -1))
    Etahr = Phihr.isel(time=time).values
    EEtahr = np.abs(Phihr).max().values
    loglog = axis.plot(kr, Etahr, color='black', label='radial')
    if local:
        Phihz = ds.Etahz.isel(kx=slice(None, None, -1)).cumsum("kx").isel(kx=slice(None, None, -1))
        Phihm = ds.Etahm.isel(ky=slice(None, None, -1)).cumsum("ky").isel(ky=slice(None, None, -1))
        Etahz = Phihz.isel(time=time).values
        Etahm = Phihm.isel(time=time).values
        EEtahz = np.abs(Phihz).max().values
        EEtahm = np.abs(Phihm).max().values
        loglog = axis.plot(ky, Etahm, color=BLUE, label='meridional')
        loglog = axis.plot(kx, Etahz, color=RED, label='zonal')
        EEtah = np.max([EEtahr, EEtahm, EEtahz])
    else:
        EEtah = EEtahr
    
    axis.axvline(k_f, color=YELLOW, linestyle='--', label='forcing')
    axis.axvline(k_nu, color=GREEN, linestyle='--', label='viscosity')

    axis.set_title('Directional Enstrophy Spectral Flux $\\hat \\phi_{D}$' + f' | $ \\hat \\phi = {EEtah:.1e}$')
    axis.set_xlabel('k')
    axis.set_ylabel('$\\phi(k)$')
    axis.set_xscale('log')
    axis.set_ylim(- EEtah * 10**(logmax), EEtah * 10**(logmax))
    axis.grid(True)
    axis.legend()
    return loglog

PLOTS = {
    'q': plot_relative_vorticity,
    'ux': plot_zonal_velocity,
    'uy': plot_meridional_velocity,
    'p': plot_stream_function,
    'e': plot_energy_density,
    'z': plot_enstrophy_density,
    'v': plot_absolute_velocity,
    'qp': plot_potential_vorticity,
    'Qz': plot_average_zonal_vorticity,
    'Qm': plot_average_meridional_vorticity,
    'Uz': plot_average_zonal_velocity,
    'Um': plot_average_meridional_velocity,
    'eh': plot_energy_spectral_density,
    'zh': plot_enstrophy_spectral_density,
}

PLOTS_COLORBAR = {
    'q': True,
    'ux': True,
    'uy': True,
    'p': True,
    'e': True,
    'z': True,
    'v': True,
    'qp': True,
    'Qz': False,
    'Qm': False,
    'Uz': False,
    'Um': False,
    'eh': True,
    'zh': True,
}

FIELDS = {
    'q': 'q',
    'u': 'ux',
    'v': 'uy',
    'p': 'p',
    'e': 'e',
    'z': 'z',
    'A': 'v',
    'P': 'qp',
}