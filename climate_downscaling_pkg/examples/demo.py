"""Generate small independent synthetic inputs under a new output folder."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import xarray as xr
from climate_downscaling.core import UNITS
from climate_downscaling import run

def demo(folder):
    folder=Path(folder)
    folder.mkdir(parents=True,exist_ok=False)
    rng=np.random.default_rng(27)
    for name,n,first,last in [("model",3,"2005","2015"),("reference",5,"2005","2015"),("ssp245",3,"2015","2017")]:
        time=pd.date_range(first,last,inclusive="left")
        grid=dict(time=time,lat=np.linspace(24,22,n),lon=np.linspace(111,113,n))
        ds=xr.Dataset(coords=grid)
        for v,u in UNITS.items():
            x=rng.gamma(2,2,(len(time),n,n))
            if v=="tas": x+=18+(name=="ssp245")*2
            if v=="rsds": x=300*x/(x+3)
            if v=="pr": x[x<2]=0
            ds[v]=(("time","lat","lon"),x.astype("f4"),{"units":u})
        ds.to_netcdf(folder/(name+".nc"))
    for v in UNITS:
        cfg=dict(variable=v,historical="model.nc",reference="reference.nc",
                 future=dict(ssp245="ssp245.nc"),tile=3,output="results_"+v)
        (folder/(v+".json")).write_text(json.dumps(cfg,indent=2),encoding="utf8")
        print(run(cfg,folder))

if __name__=="__main__":
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument("folder",nargs="?",default="demo_output")
    demo(p.parse_args().folder)
