"""Array API. Arrays always use (time, latitude, longitude)."""
from dataclasses import dataclass, asdict
import json
import numpy as np
import xarray as xr
from . import tas, pr, flux

UNITS = {"tas":"degC", "rsds":"W m-2", "sfcWind":"m s-1", "pr":"mm day-1"}


def dates(time):
    t = xr.DataArray(np.asarray(time), dims="time")
    if t.size == 0:
        raise ValueError("Empty time axis")
    y,m,d = (getattr(t.dt, k).values.astype(int) for k in ("year","month","day"))
    if d[0]!=1 or d[-1]!=t.dt.days_in_month.values[-1]:
        raise ValueError("Use complete months")
    if np.any(np.diff(t.values).astype("timedelta64[s]") != np.timedelta64(86400,"s")):
        raise ValueError("Expected contiguous daily data without duplicate times")
    return y,m,d


def field(a, n):
    a = np.asarray(a, dtype="f4")
    if a.ndim!=3 or a.shape[0]!=n or not np.isfinite(a).all():
        raise ValueError("Expected finite (time,lat,lon) data matching dates")
    return a


@dataclass(frozen=True)
class Options:
    variable: str
    tail: str = "constant"
    rain_cap: float = 400.
    def __post_init__(self):
        if self.variable not in UNITS or self.tail not in ("constant","linear"):
            raise ValueError("Unsupported variable or tail")
        if self.rain_cap <= 0 or np.isnan(self.rain_cap):
            raise ValueError("Invalid precipitation cap")
        if self.tail=="linear" and self.variable not in ("rsds","sfcWind"):
            raise ValueError("Linear tail is only implemented for radiation and wind")


class Corrector:
    """Fit / apply one tile. Regional annual adjustment belongs to the pipeline."""
    def __init__(self, variable, **kwargs):
        self.options = Options(variable, **kwargs)

    def fit(self, model, time, reference, ref_time):
        y,m,_ = dates(time)
        a,b,_ = dates(ref_time)
        x,o = field(model,len(y)),field(reference,len(a))
        if (x.shape[1:]!=o.shape[1:] or not np.array_equal(np.unique(100*y+m),np.unique(100*a+b))
                or m[0]!=1 or m[-1]!=12):
            raise ValueError("Training data must span the same complete years and grid")
        v=self.options.variable
        self.shape=x.shape[1:]
        if v=="tas":
            self.params=tas.fit_temperature_parameters(x,y,m,o,a,b)
        elif v=="pr":
            self.params=pr.derive_parameters(x,y,m,o,a,b,y.min(),y.max())
        else:
            self.params=flux.fit(x,y,m,o,a,b)
        return self

    def transform(self, model, time):
        y,m,d=dates(time)
        x=field(model,len(y))
        if x.shape[1:]!=self.shape:
            raise ValueError("Model and fitted spatial shapes differ")
        v=self.options.variable
        if v=="tas":
            return tas.apply_temperature_correction(x,y,m,d,self.params)
        if v=="pr":
            return pr.apply_correction(x,y,m,self.params,self.options.rain_cap)[2]
        return flux.apply(x,y,m,self.params,1420. if v=="rsds" else 75.,self.options.tail)

    def save(self,path):
        with open(path,"xb") as f:
            np.savez_compressed(f,options=json.dumps(asdict(self.options)),shape=self.shape,**self.params)

    @classmethod
    def load(cls,path):
        with np.load(path,allow_pickle=False) as f:
            obj=cls(**json.loads(str(f["options"])))
            obj.shape=tuple(f["shape"])
            obj.params={k:f[k] for k in f.files if k not in ("shape","options")}
        return obj
