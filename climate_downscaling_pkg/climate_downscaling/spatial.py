"""Rectilinear grids, including descending latitudes and China in 0..360 grids."""
import numpy as np
from scipy.interpolate import RegularGridInterpolator


def axis(x):
    x=np.asarray(x,float)
    if x.ndim!=1 or not x.size or not np.isfinite(x).all() or not (
        (np.diff(x)>0).all() or (np.diff(x)<0).all()):
        raise ValueError("Coordinates must be strictly monotone 1D")
    return x


def bracket(x,target):
    z=axis(x)
    if z.size<2:
        raise ValueError("Bilinear interpolation needs at least two source nodes per axis")
    v=z if z[0]<z[-1] else z[::-1]
    a,b=min(target),max(target)
    if a<v[0]-1e-6 or b>v[-1]+1e-6:
        raise ValueError("Target outside source grid. Supply a buffered source.")
    i=max(0,np.searchsorted(v,a)-1)
    j=min(len(v),np.searchsorted(v,b,side="right")+1)
    return slice(i,j) if z[0]<z[-1] else slice(len(z)-j,len(z)-i)


def bilinear(data,lat,lon,target_lat,target_lon):
    lat,lon=axis(lat),axis(lon)
    a,b=axis(target_lat),axis(target_lon)
    bracket(lat,a)
    bracket(lon,b)
    x=np.asarray(data)
    if x.ndim!=3 or x.shape[1:]!=(len(lat),len(lon)):
        raise ValueError("Expected data shaped (time,lat,lon)")
    grid=np.meshgrid(np.clip(a,lat.min(),lat.max()),np.clip(b,lon.min(),lon.max()),indexing="ij")
    f=RegularGridInterpolator((lat,lon),np.moveaxis(x,0,-1),bounds_error=True)
    result=np.moveaxis(f(tuple(grid)),-1,0).astype("f4")
    if not np.isfinite(result).all():
        raise ValueError("Missing source neighbours. Check coverage and masks.")
    return result
