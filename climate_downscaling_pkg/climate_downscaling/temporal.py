"""Optional single-site hourly analogues. Independent of the daily correction path."""
import numpy as np
from .core import UNITS


def hourly_analog(daily, months, history, historical_months):
    """Use a common observed day for all variables. Returns profiles and 0-based indices.

    Inputs are dicts of (n,) daily targets and (m,24) reference values.
    Precipitation must be mm per day and mm per hour; all other variables use means.
    Calendar months constrain candidates. Standardized Euclidean distance scores them.
    """
    keys=sorted(daily)
    if not keys or set(keys)!=set(history) or not set(keys)<=UNITS.keys():
        raise ValueError("Supply matching supported variable keys")
    months,hm=np.asarray(months),np.asarray(historical_months)
    for m in (months,hm):
        if m.ndim!=1 or not m.size or not np.isin(m,np.arange(1,13)).all():
            raise ValueError("Expected integer calendar months 1..12")
    target=np.column_stack([np.asarray(daily[k],float) for k in keys])
    profiles=np.stack([np.asarray(history[k],float) for k in keys],axis=-1)
    if target.shape!=(months.size,len(keys)) or profiles.shape!=(hm.size,24,len(keys)):
        raise ValueError("Mismatched daily or historical shape")
    if not np.isfinite(target).all() or not np.isfinite(profiles).all():
        raise ValueError("Missing data")
    means=profiles.mean(axis=1)
    nonnegative=np.array([k!="tas" for k in keys])
    if (target[:,nonnegative]<0).any() or (profiles[:,:,nonnegative]<0).any():
        raise ValueError("Negative wind, precipitation or radiation")
    if "pr" in keys: means[:,keys.index("pr")]*=24.
    out=np.empty((months.size,24,len(keys)))
    index=np.empty(months.size,int)
    for month in np.unique(months):
        pool=np.flatnonzero(hm==month)
        if not pool.size: raise ValueError(f"No historical month {month}")
        sd=means[pool].std(axis=0)
        sd[sd<1e-8]=1.
        for i in np.flatnonzero(months==month):
            goal=target[i]
            possible=np.all((means[pool]>0)|(goal<=0)|~nonnegative,axis=1)
            if "pr" in keys and goal[keys.index("pr")]==0:
                possible &= means[pool,keys.index("pr")]==0
            choices=pool[possible]
            if not choices.size: raise ValueError(f"No compatible historical analogue for row {i}")
            score=np.sum(((means[choices]-goal)/sd)**2,axis=1)
            j=index[i]=choices[np.argmin(score)]
            for col,k in enumerate(keys):
                if k=="tas": out[i,:,col]=profiles[j,:,col]+(goal[col]-means[j,col])
                elif goal[col]==0: out[i,:,col]=0
                else: out[i,:,col]=profiles[j,:,col]*(goal[col]/means[j,col])
    return {k:out[:,:,c] for c,k in enumerate(keys)},index
