"""CF NetCDF input. Concatenate chronologically without loading full spatial fields."""
from pathlib import Path
import numpy as np
import netCDF4 as nc
from .core import dates, UNITS
from .spatial import bracket, axis, bilinear


def convert(x,var,units):
    u=units.lower().replace(" ","").replace("**","").replace("^","").replace("−","-")
    if var=="tas":
        if u in ("k","kelvin","degk"): return x-273.15
        if u in ("c","degc","celsius","degree_celsius","degrees_celsius","°c"): return x
    if var=="sfcWind" and u in ("ms-1","m/s"): return x
    if var=="rsds":
        if u in ("wm-2","w/m2"): return x
        if u in ("jm-2","j/m2"): return x/86400.
    if var=="pr":
        if u in ("kgm-2s-1","kg/m2/s","mm/s"): return x*86400.
        if u in ("mm","mmday-1","mmd-1","mm/day","kgm-2","kgm-2day-1"): return x
        if u in ("m","m/day","mday-1"): return x*1000.
    raise ValueError(f"Unknown {var} daily units {units!r}. Specify units explicitly.")


class Source:
    def __init__(self,spec,var,base):
        if isinstance(spec,(str,list)): spec={"files":spec}
        paths=spec["files"]
        self.files=[]
        self.name=spec.get("name",var)
        self.var=var
        times=[]
        start_year,end_year=spec.get("years",[1,9999])
        for path in ([paths] if isinstance(paths,str) else paths):
            path=Path(base)/path
            with nc.Dataset(path) as ds:
                v=ds[self.name]
                dims=v.dimensions
                names=[next((k for k in opts if k in dims),None) for opts in
                       (("time","valid_time"),("lat","latitude"),("lon","longitude"))]
                if len(dims)!=3 or None in names:
                    raise ValueError(f"Expected 3-D time/lat/lon in {path}, got {dims}")
                t,la,lo=(ds[k] for k in names)
                cal=getattr(t,"calendar","standard")
                lat,lon=axis(la[:]),axis(lo[:])
                if self.files and (cal!=self.calendar or not np.array_equal(self.lat,lat)
                                   or not np.array_equal(self.lon,lon)):
                    raise ValueError("Different grids/calendars within one series")
                self.calendar,self.lat,self.lon=cal,lat,lon
                dt=nc.num2date(t[:],t.units,calendar=cal,only_use_cftime_datetimes=True)
                ix=np.flatnonzero([start_year<=z.year<=end_year for z in dt])
                if not ix.size: continue
                if np.any(np.diff(ix)!=1): raise ValueError("Unsorted dates")
                times.extend(dt[ix])
                units=spec.get("units",getattr(v,"units",""))
                convert(np.array([1.]),var,units)
                self.files.append((path,tuple(dims.index(k) for k in names),units,int(ix[0]),int(ix[-1])+1))
        self.time=np.asarray(times)
        self.year,self.month,self.day=dates(self.time)

    def read(self,a,b):
        i,j=bracket(self.lat,a),bracket(self.lon,b)
        out=np.empty((len(self.time),len(a),len(b)),dtype="f4")
        start=0
        for path,order,u,first,last in self.files:
            with nc.Dataset(path) as ds:
                v=ds[self.name]
                for k in range(first,last,366):
                    key=[slice(None)]*3
                    key[order[0]],key[order[1]],key[order[2]]=slice(k,min(k+366,last)),i,j
                    x=np.ma.asarray(v[tuple(key)],dtype="f8").filled(np.nan).transpose(order)
                    val=convert(x,self.var,u)
                    if np.array_equal(a,self.lat[i]) and np.array_equal(b,self.lon[j]):
                        out[start:start+len(x)]=val
                    else:
                        out[start:start+len(x)]=bilinear(val,self.lat[i],self.lon[j],a,b)
                    start+=len(x)
        if not np.isfinite(out).all(): raise ValueError("Missing values within selected tile")
        if self.var!="tas":
            np.maximum(out,0,out=out)
        return out


def create(path,src,lat,lon,tile):
    ds=nc.Dataset(path,"w",clobber=False,format="NETCDF4")
    try:
        for name,coord,unit in [("lat",lat,"degrees_north"),("lon",lon,"degrees_east")]:
            ds.createDimension(name,len(coord))
            v=ds.createVariable(name,"f8",(name,))
            v.units=unit
            v[:]=coord
        ds.createDimension("time",len(src.time))
        t=ds.createVariable("time","f8",("time",))
        t.calendar=src.calendar
        t.units="days since 1900-01-01"
        t[:]=nc.date2num(src.time,t.units,t.calendar)
        for name in (src.var+"_raw",src.var):
            v=ds.createVariable(name,"f4",("time","lat","lon"),fill_value=np.nan,zlib=True,complevel=2,
                chunksizes=(min(365,len(src.time)),min(tile,len(lat)),min(tile,len(lon))))
            v.units=UNITS[src.var]
        ds.status="incomplete"
        return ds
    except Exception:
        ds.close()
        raise
