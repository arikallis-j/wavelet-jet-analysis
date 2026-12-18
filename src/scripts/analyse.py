import typer
import qgtoolbox as qg
import xarray as xr
import numpy as np

from tqdm import tqdm
from xbatcher import BatchGenerator

def make_wavelet_grid(ds_raw, scalogram='average', scale='linear', n_morlet = 1, n_theta = 4):
    n_grid = ds_raw.attrs['grid.n_grid']
    x0 = 2*np.pi/n_grid
    if scale=='linear':
        k_vals = np.arange(1, n_grid//2 + 1).astype(float)[::-1]
    elif scale=='log':
        k_vals = np.geomspace(1, n_grid//2, n_grid//2).astype(float)[::-1]
    else:
        raise Warning(f"There is no implementation of {scale} scale")

    s_vals = (2*np.pi) * n_morlet / (k_vals * x0)
    da = xr.Dataset(
        coords={
            "s": s_vals,
        },
        attrs={
            'scalogram': scalogram,
            'scale': scale,
            'n_theta': n_theta,
            'n_morlet': n_morlet,
            'x0': x0,
        }
    )
    return da


def analyse_ds(
    exp: str = 'atm', 
    n_epoch: int = 1, 
    k_epoch: int = 0, 
    delta: int = 1, 
    n_batch: int = 1,
    method: str ='statistics', 
    scale: str ='linear', 
    name: str = None,
):
    dm = qg.DataManager()
    sim_path = dm.make_dir(path=dm.raw, name=exp)
    stat_path = dm.make_dir(path=dm.processed, name=method)
    res_path = dm.make_dir(path=stat_path, name=exp)
    
    cfg_path = dm.config / f"{exp}.yaml"
    ds_sim_path = sim_path / f"{exp}.nc"
    ds_res_path = res_path / f"{exp}_d{delta}{'-' if name is not None else ''}{name if name is not None else ''}.nc"

    ds_raw = qg.load_simulation(ds_sim_path, n_epoch=n_epoch, k_epoch=k_epoch+1)
    ds_raw = ds_raw.isel(time=range(len(ds_raw.time)-1, -1, -delta)[::-1])
    da_wavelet = make_wavelet_grid(ds_raw, scalogram='average', scale=scale)
    time_steps = np.round(ds_raw.time.values, 1)
    print(f"time = [{time_steps[0]:.0f}, ... ,{time_steps[-1]:.0f}] (len = {len(time_steps)})")
    
    input_dims = {
        dim: n_batch if dim == "time" else ds_raw.sizes[dim]
        for dim in ds_raw.dims
    }

    bgen = BatchGenerator(ds_raw, input_dims=input_dims)
    
    batches = []
    for batch in tqdm(bgen):
        if method == 'statistics':
            batch = qg.calc_statistics(batch)
        elif method == 'fourier':
            batch = qg.calc_statistics(batch)
            batch = qg.calc_fourier(batch)
        elif method == 'wavelet':
            batch = qg.calc_statistics(batch)
            batch = qg.calc_fourier(batch)
            batch = qg.calc_wavelets(batch, da_wavelet)
        elif method == 'wavelet-zonal':
            da_wavelet.attrs['scalogram'] = 'zonal'
            batch = qg.calc_statistics(batch)
            batch = qg.calc_fourier(batch)
            batch = qg.calc_wavelets(batch, da_wavelet)
        elif method == 'wavelet-meridional':
            da_wavelet.attrs['scalogram'] = 'meridional'
            batch = qg.calc_statistics(batch)
            batch = qg.calc_fourier(batch)
            batch = qg.calc_wavelets(batch, da_wavelet)
        elif method == 'wavelet-full':
            da_wavelet.attrs['scalogram'] = 'full'
            batch = qg.calc_statistics(batch)
            batch = qg.calc_fourier(batch)
            batch = qg.calc_wavelets(batch, da_wavelet)
        else:
            raise Warning(f"There is no implementation of {method} method")
        batches.append(batch)

    ds_res = xr.concat(batches, dim='time', data_vars='all')
    with xr.set_options(display_max_rows=100): 
        print(ds_res)
    
    qg.save_dataset(data=ds_res, path=ds_res_path)

    return None

if __name__ == '__main__':
    typer.run(analyse_ds)