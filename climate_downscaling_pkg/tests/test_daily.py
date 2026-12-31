import unittest
import tempfile
from pathlib import Path
import numpy as np
import pandas as pd
import xarray as xr
import cftime
from climate_downscaling import Corrector, bilinear, run
from climate_downscaling.core import dates, UNITS
from climate_downscaling.io import convert
from climate_downscaling import pr,flux


class Tests(unittest.TestCase):
    def test_grid(self):
        a=np.array([[[2,4],[0,2]]])
        self.assertEqual(bilinear(a,[1,0],[0,1],[.5],[.5]).item(),2)
        with self.assertRaises(ValueError): bilinear(a,[1,0],[0,1],[2],[.5])

    def test_calendar(self):
        for calendar,n in [("noleap",365),("360_day",360),("standard",366)]:
            t=cftime.num2date(np.arange(n),"days since 2000-01-01",calendar=calendar)
            self.assertEqual(dates(t)[1][-1],12)
            with self.assertRaises(ValueError): dates(np.delete(t,8))

    def test_units(self):
        self.assertAlmostEqual(convert(273.15,"tas","K"),0)
        self.assertEqual(convert(1,"pr","kg m-2 s-1"),86400)
        self.assertEqual(convert(86400,"rsds","J m**-2"),1)
        with self.assertRaises(ValueError): convert(1,"pr","unknown")

    def test_cap_and_tail(self):
        np.testing.assert_allclose(pr.cap_preserving_total([1,9],10,6),[4,6])
        x=np.array([3.])[:,None,None]
        q=np.arange(3.)[:,None,None]
        self.assertEqual(flux.map_normalised_values(x,q,q).item(),2)
        self.assertEqual(flux.map_normalised_values(x,q,q,"linear").item(),3)

    def test_params(self):
        t=pd.date_range("2000","2004",inclusive="left")
        x=np.random.default_rng(5).random((len(t),2,2)).astype("f4")
        with tempfile.TemporaryDirectory(dir=".") as tmp:
            for v in UNITS:
                c=Corrector(v).fit(x,t,x+1,t)
                p=Path(tmp)/v
                c.save(p)
                y=c.transform(x,t)
                np.testing.assert_array_equal(y,Corrector.load(p).transform(x,t))
                if v=="tas": np.testing.assert_allclose(y,x+1,atol=2e-6)
                if v=="pr":
                    self.assertLess(pr.conservation_error(x,y,t.year.values,t.month.values,c.params["monthly_factor"]),1e-4)

    def test_hourly(self):
        from climate_downscaling.temporal import hourly_analog
        hist={k:np.ones((2,24))*2 for k in UNITS}
        hist["pr"][0]=0
        hist["rsds"][:,:6]=0
        target={k:[0.,5.] for k in UNITS}
        y,index=hourly_analog(target,[1,1],hist,[1,1])
        np.testing.assert_array_equal(index,[0,1])
        for k in UNITS:
            agg=y[k].sum(1) if k=="pr" else y[k].mean(1)
            np.testing.assert_allclose(agg,target[k])
        self.assertEqual(y["rsds"][1,2],0.)

    def test_netcdf(self):
        with tempfile.TemporaryDirectory(dir=".") as tmp:
            root=Path(tmp)
            rng=np.random.default_rng(43)
            for v,u in UNITS.items():
                for k,n,t in [("historical",2,("2005","2011")),("reference",3,("2005","2011")),
                              ("ssp245",2,("2015","2016"))]:
                    time=pd.date_range(*t,inclusive="left")
                    x=rng.uniform(.1,10,(len(time),n,n)).astype("f4")
                    data=xr.DataArray(x,dims=["time","lat","lon"],name=v,attrs={"units":u},
                        coords={"time":time,"lat":np.linspace(24,22,n),"lon":np.linspace(110,112,n)})
                    data.to_netcdf(root/(k+".nc"))
                cfg=dict(variable=v,historical="historical.nc",reference="reference.nc",future=dict(ssp245="ssp245.nc"))
                cfg["reference"]={"files":"reference.nc","years":[2005,2010]}
                if v=="rsds":
                    mask=xr.DataArray(np.eye(3),dims=["lat","lon"],coords={"lat":[24,23,22],"lon":[110,111,112]},name="mask")
                    mask.to_netcdf(root/"mask.nc")
                    cfg["mask"]="mask.nc"
                for block in [2,4]:
                    out=run(dict(cfg,output=v+str(block),tile=block),root)
                    for name in ["historical","ssp245"]:
                        with xr.open_dataset(out/(name+".nc")) as ds:
                            self.assertEqual(ds.status,"complete")
                            if v=="rsds":
                                np.testing.assert_array_equal(np.isfinite(ds[v].values[0]),np.eye(3,dtype=bool))
                            else: self.assertTrue(np.isfinite(ds[v].values).all())
                            if block==4:
                                with xr.open_dataset(root/(v+"2")/(name+".nc")) as other:
                                    np.testing.assert_allclose(ds[v].values,other[v].values,atol=2e-5,rtol=1e-5)
                with self.assertRaises(FileExistsError): run(dict(cfg,output=v+"2"),root)
