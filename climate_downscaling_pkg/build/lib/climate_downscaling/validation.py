"""Marginal and change-signal diagnostics; no paired weather assumption."""
import numpy as np
from scipy.ndimage import maximum_filter1d, uniform_filter1d

LEVELS=[.01,.05,.5,.95,.99]


def quantile_error(model,reference):
    return np.quantile(model,LEVELS,axis=0)-np.quantile(reference,LEVELS,axis=0)


def delta_error(raw_hist,raw_future,corrected_hist,corrected_future,relative=False):
    def delta(h,f):
        a,b=(np.quantile(x,LEVELS,axis=0) for x in (h,f))
        if not relative: return b-a
        return np.divide(b-a,a,out=np.full_like(a,np.nan),where=np.abs(a)>1e-8)
    return delta(corrected_hist,corrected_future)-delta(raw_hist,raw_future)


def radiation_bound(values,month,day):
    """Empirical envelope, for QC only. Calendar month/day indexing skips absent dates."""
    keys=100*np.asarray(month)+np.asarray(day)
    unique,idx=np.unique(keys,return_inverse=True)
    peak=np.full((len(unique),*values.shape[1:]),-np.inf)
    np.maximum.at(peak,idx,values)
    smooth=uniform_filter1d(maximum_filter1d(peak,31,axis=0,mode="wrap"),31,axis=0,mode="wrap")
    return smooth[idx]
