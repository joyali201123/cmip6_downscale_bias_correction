"""Optional read-only check using the adjacent 1980 raw GFDL 3-hour file."""
from pathlib import Path
import numpy as np
import netCDF4 as nc
from climate_downscaling import bilinear

folder=Path(__file__).resolve().parents[2]/"CMIP6_GBA_rsds_3hr"/"GFDL-ESM4"/"historical"/"yearly_GBA"
path=next(folder.glob("rsds_3hr_*_1980_GBA.nc"))
with nc.Dataset(path) as ds:
    t=ds["time"]
    if not (t.units.startswith("hours since 1980-01-01 01:30") and np.allclose(t[:],np.arange(0,8760,3))):
        raise ValueError("Expected eight aligned 3-hour means per day")
    x=ds["rsds"][:].reshape(365,8,5,4).mean(1)
    z=bilinear(x,ds["lat"][:],ds["lon"][:],np.arange(20.5,24.51,.25),np.arange(110.75,114.26,.25))
    print(path.name,z.shape,z.min(),z.max(),np.isfinite(z).all())
