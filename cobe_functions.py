#imports
import numpy as np
import xarray as xr
import datetime as dt

def read_latest_sst(filename: str, var: str = "sst") -> np.ndarray:
    try:
        ds = xr.open_dataset(filename, engine="netcdf4")
    except Exception:
        ds = xr.open_dataset(filename, engine="h5netcdf")
    da = ds[var].isel(time=-1).squeeze(drop=True)
    arr = da.to_numpy()
# masking common NetCDF missing values
    for key in ("_FillValue", "missing_value"):
        mv = da.attrs.get(key)
        if mv is not None:
            arr = np.where(arr == mv, np.nan, arr)
    return arr

def read_sst_cube(filename: str, var: str = "sst"):
    ds = xr.open_dataset(filename)
    da = ds[var].transpose("time", "lat", "lon")
    sst = da.to_numpy()
    lats = ds["lat"].to_numpy()
    lons = ds["lon"].to_numpy()
    times = ds["time"].to_numpy()
    return sst, lats, lons, times

# part 3 of lab 5
def extract_timeseries(lat, lon, sst, lats, lons):
    if np.nanmin(lons) >= 0:
        lon = lon % 360
    lat = int(np.argmin(np.abs(lats - lat)))
    lon = int(np.argmin(np.abs(lons - lon)))
    return sst[:, lat, lon]

def load_time(filename: str, time_var: str = "time"):
    ds = xr.open_dataset(filename)  # decode_times=True by default
    vals = ds[time_var].values
# converting to python datetime
    if np.issubdtype(vals.dtype, np.datetime64):
        return np.array(
            [dt.datetime.utcfromtimestamp(int(v.astype('datetime64[s]').astype(np.int64))) for v in vals],
            dtype=object
        )
    t = np.asarray(vals, dtype=float)
#setting the reference date and returning array
    epoch = dt.datetime(1891, 1, 1)
    return np.array([epoch + dt.timedelta(days=d) for d in t], dtype=object)
