"""Tile-wise daily processing with a separate region-wide trend pass."""
from contextlib import ExitStack
import json
from pathlib import Path
import numpy as np
from .core import Corrector, Options
from . import flux, pr
from .io import Source, create
from .validation import quantile_error, delta_error, radiation_bound, LEVELS


def tiles(shape,size):
    for i in range(0,shape[0],size):
        for j in range(0,shape[1],size):
            yield slice(i,i+size),slice(j,j+size)


def regional(hist,ds,obs,lat,lon,block,anchor,mask):
    """Use the whole grid, never individual tile means, for trend and anchor."""
    years=np.unique(hist.year)
    keep=(years>=anchor[0]) & (years<=anchor[1])
    if len(years)<6 or not keep.any():
        raise ValueError("Regional adjustment needs >=6 years and an overlapping anchor period")
    weights=np.cos(np.deg2rad(lat))[:,None]*np.ones((1,len(lon)))
    weights*=mask
    weights/=weights.sum()
    def avg(x): return np.sum(x*weights,axis=(1,2))
    var=hist.var
    upper=1420. if var=="rsds" else 75.
    arr=ds[var]
    annual=np.empty_like(obs)
    for i,j in tiles(weights.shape,block):
        annual[:,i,j]=flux.annual_fields(np.asarray(arr[:,i,j]),hist.year)[1]
    factors=flux.historical_trend_factors(avg(annual),avg(obs))
    if not np.isfinite(factors).all(): raise ValueError("Invalid regional trend factors")
    scale=np.empty_like(weights,dtype='f4')
    final=np.empty_like(obs)
    for i,j in tiles(weights.shape,block):
        x=flux.apply_annual_factors(np.asarray(arr[:,i,j]),hist.year,years,factors,upper)
        mean=x.mean(axis=0)
        target=np.asarray(ds["reference_mean"][i,j])
        s=np.clip(np.divide(target,mean,out=np.ones_like(mean),where=mean>1e-8),.5,1.5)
        scale[i,j]=s
        x=np.clip(x*s,0,upper)
        arr[:,i,j]=x
        final[:,i,j]=flux.annual_fields(x,hist.year)[1]
    denom=avg(annual*scale)[keep].mean()
    if denom<=0: raise ValueError("Zero anchor denominator")
    ds.trend_factors=factors
    ds.createVariable("spatial_scale","f4",("lat","lon"),fill_value=np.nan)[:]=scale
    ds.anchor_factor=float(avg(final)[keep].mean()/denom)
    return scale,ds.anchor_factor


def run(config,base="."):
    """Run one variable/model, optional future scenarios. Outputs must be new."""
    v=config["variable"]
    scope=config.get("trend_scope","regional" if v in ("rsds","sfcWind") else "none")
    if scope not in ("regional","none") or (scope=="regional" and v not in ("rsds","sfcWind")):
        raise ValueError("Invalid trend scope for variable")
    options=config.get("options",{})
    Options(v,**options)
    h=Source(config["historical"],v,base)
    r=Source(config["reference"],v,base)
    future={k:Source(s,v,base) for k,s in config.get("future",{}).items()}
    if not all(k.isidentifier() and k.lower()!="historical" for k in future):
        raise ValueError("Use scenario keys like ssp245")
    if not np.array_equal(np.unique(h.year),np.unique(r.year)) or h.month[0]!=1 or h.month[-1]!=12:
        raise ValueError("Historical and reference files must span the same complete years")
    west,south,east,north=config.get("bbox",[r.lon.min(),r.lat.min(),r.lon.max(),r.lat.max()])
    lat=r.lat[(r.lat>=south)&(r.lat<=north)]
    lon=r.lon[(r.lon>=west)&(r.lon<=east)]
    shape=(len(lat),len(lon))
    block=int(config.get("tile",12))
    if not min(shape) or block<1: raise ValueError("Empty grid or invalid tile")
    mask=np.ones(shape,bool)
    if "mask" in config:
        import netCDF4 as nc
        with nc.Dataset(Path(base)/config["mask"]) as md:
            if (md["mask"].dimensions!=("lat","lon") or not np.array_equal(md["lat"][:],lat)
                    or not np.array_equal(md["lon"][:],lon)):
                raise ValueError("mask.nc must match the selected reference grid")
            mask=np.ma.filled(md["mask"][:],0)>0
        if not mask.any(): raise ValueError("Empty mask")
    output=Path(base)/config["output"]
    output.mkdir(parents=True,exist_ok=False)
    (output/"run.json").write_text(json.dumps(config,indent=2,ensure_ascii=False),encoding="utf8")
    with ExitStack() as stack:
        series={"historical":h,**future}
        files={k:stack.enter_context(create(output/(k+".nc"),s,lat,lon,block)) for k,s in series.items()}
        hist=files["historical"]
        obs=np.empty((len(np.unique(h.year)),*shape),dtype="f4")
        hist.createVariable("reference_mean","f4",("lat","lon"),fill_value=np.nan)
        for k,ds in files.items():
            ds.trend_scope=scope
            ds.createDimension("quantile",len(LEVELS))
            ds.createVariable("quantile","f8",("quantile",))[:]=LEVELS
            for name in (["raw_bias","corrected_bias"] if k=="historical" else ["delta_error"]):
                ds.createVariable(name,"f4",("quantile","lat","lon"),fill_value=np.nan)
            if v=="rsds": ds.createVariable("above_envelope_days","i4",("lat","lon"),fill_value=-1)
        for i,j in tiles(shape,block):
            a,b=lat[i],lon[j]
            x,o=h.read(a,b),r.read(a,b)
            obs[:,i,j]=flux.annual_fields(o,r.year)[1]
            hist["reference_mean"][i,j]=o.mean(axis=0)
            corr=Corrector(v,**options).fit(x,h.time,o,r.time)
            if config.get("save_params",False): corr.save(output/f"base_{i.start}_{j.start}.npz")
            for name,s in series.items():
                raw=x if name=="historical" else s.read(a,b)
                y=corr.transform(raw,s.time)
                ds=files[name]
                ds[v+"_raw"][:,i,j]=raw
                ds[v][:,i,j]=y
                if v=="pr":
                    err=pr.conservation_error(raw,y,s.year,s.month,corr.params["monthly_factor"])
                    ds.max_monthly_residual_mm=max(getattr(ds,"max_monthly_residual_mm",0.),err)
        if scope=="regional":
            scale,anchor=regional(h,hist,obs,lat,lon,block,config.get("anchor",[2005,2014]),mask)
        for i,j in tiles(shape,block):
            o=r.read(lat[i],lon[j])
            x,y=(np.asarray(hist[n][:,i,j]) for n in [v+"_raw",v])
            hist["raw_bias"][:,i,j]=quantile_error(x,o)
            hist["corrected_bias"][:,i,j]=quantile_error(y,o)
            for name,s in series.items():
                ds=files[name]
                z=np.asarray(ds[v][:,i,j])
                if name!="historical":
                    if scope=="regional":
                        z=np.clip(z*scale[i,j]*anchor,0,1420 if v=="rsds" else 75)
                        ds[v][:,i,j]=z
                    ds["delta_error"][:,i,j]=delta_error(x,np.asarray(ds[v+"_raw"][:,i,j]),y,z)
                if v=="rsds":
                    ds["above_envelope_days"][i,j]=(z>radiation_bound(z,s.month,s.day)+1e-5).sum(axis=0)
        for ds in files.values():
            if "mask" in config:
                ds.createVariable("mask","i1",("lat","lon"))[:]=mask
                for name,z in ds.variables.items():
                    if name=="mask" or z.dimensions[-2:]!=("lat","lon"): continue
                    for i,j in tiles(shape,block):
                        if mask[i,j].all(): continue
                        key=(slice(None),i,j) if z.ndim==3 else (i,j)
                        values=z[key]
                        z[key]=np.ma.array(values,mask=np.broadcast_to(~mask[i,j],values.shape))
            ds.status="complete"
    return output
