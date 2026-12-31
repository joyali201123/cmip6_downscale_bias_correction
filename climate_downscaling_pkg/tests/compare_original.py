"""Optional regression against an explicitly trusted original source directory."""
import sys,ast,hashlib
from pathlib import Path
import warnings
import contextlib,io
import numpy as np
import pandas as pd
from climate_downscaling import Corrector
from climate_downscaling import flux

def compare(folder):
    dates=pd.date_range("2005","2015",inclusive="left")
    y,m,d=[getattr(dates,k).values for k in ("year","month","day")]
    rng=np.random.default_rng(1998)
    for line in Path("SOURCE_SHA256.txt").read_text().splitlines():
        digest,file=line.split()
        path=Path(folder)/file
        if hashlib.sha256(path.read_bytes()).hexdigest()!=digest:
            raise ValueError("Original source changed: "+file)
        v=file.split("_")[0].replace("sfcwind","sfcWind")
        a=np.array([22.,23.])
        env=dict(np=np,pd=pd,warnings=warnings,TARGET_LAT=a,TARGET_LON=a,LAT=a,LON=a)
        tree=ast.parse(path.read_text(encoding="utf-8-sig"))
        const="RANK_LEVELS QUANTILE_LEVELS MIN_MULTIPLIER RSDS_MIN WIND_MIN SMOOTH_WINDOW WET_THRESHOLD DRY_MONTH_MEAN MIN_WET_SAMPLE FACTOR_BOUNDS MAX_PR QPROB SMALL".split()
        funcs="""repeated_year_month_mean check_complete check_temperature_range check_complete_field
        daily_parameter_fields days_in_year_month fit_temperature_parameters monotone_rank_quantiles
        apply_temperature_correction year_month_codes derive_parameters redistribute_drizzle
        map_normalised cap_preserving_total apply_correction map_normalised_values annual_fields
        historical_trend_factors centred_smooth apply_annual_factors regional_mean""".split()
        funcs+=["fit_"+v+"_correction","apply_"+v+"_correction"]
        tree.body=[n for n in tree.body if (isinstance(n,ast.FunctionDef) and n.name in funcs) or
            (isinstance(n,ast.Assign) and ast.unparse(n.targets[0]).strip("()").split(",")[0] in const)]
        exec(compile(tree,file,"exec"),env)
        x,o=rng.gamma(2.,2.,(2,len(y),2,2)).astype("f4")
        if v=="pr":
            x[x<1]=0
            o[o<2]=0
        model=Corrector(v).fit(x,dates,o,dates)
        with contextlib.redirect_stdout(io.StringIO()):
            if v=="pr":
                p=env["derive_parameters"](x,y,m,o,y,m,2005,2014)
                expected=env["apply_correction"](x,y,m,p)[2]
            elif v=="tas":
                p=env["fit_temperature_parameters"](x,y,m,o,y,m)
                expected=env["apply_temperature_correction"](x,y,m,d,p)
            else:
                p=env["fit_"+v+"_correction"](x,y,m,o,y,m)
                expected=env["apply_"+v+"_correction"](x,y,m,p)
                w=env["regional_mean"](env["annual_fields"](expected,y)[1])
                z=env["regional_mean"](env["annual_fields"](o,y)[1])
                np.testing.assert_array_equal(env["historical_trend_factors"](w,z),flux.historical_trend_factors(w,z))
        actual=model.transform(x,dates)
        np.testing.assert_array_equal(expected,actual)
        print(v,"max abs error",np.abs(expected-actual).max())

if __name__=="__main__":
    compare(sys.argv[1])
