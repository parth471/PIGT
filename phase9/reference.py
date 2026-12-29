"""Verify every atmospheric reference independently of neural inference."""
import json
import numpy as np
import xarray as xr
from .collect import cycles, ENDS, Path
from .engine import p, ROOT
from src.models.phase5_raw import wind, interpolate

if __name__=="__main__":
    path = Path("data/raw/era5/era5_bob.nc")
    raw = np.load(ROOT/"daily.npy","r")
    weights = np.load(ROOT/"sources.npz")["era"]
    records = {}
    with xr.open_dataset(path) as ds:
        np.testing.assert_array_equal(ds.latitude,np.arange(20,9.9,-.25))
        np.testing.assert_array_equal(ds.longitude,np.arange(80,90.1,.25))
        for i,end in enumerate(ENDS):
            fold = p.FOLDS[0 if i<5 else 1 if i<9 else 2]
            ids = np.load(ROOT/fold/"graph.npz")["indices"]
            times = [t.replace(tzinfo=None) for t in cycles(end)]
            values = ds.sel(valid_time=times)[["u10","v10","msl"]].to_array().values
            assert np.isfinite(values).all()
            u,v,pressure = values.reshape(3,7,4,41,41)
            w = weights[:,:,ids]
            speed,angle,*_ = wind(u,v,w)
            obs = np.stack((speed,angle,interpolate(pressure,w).mean(1)/100),-1)
            start = int((np.datetime64(times[0].date())-p.START).astype(int))
            np.testing.assert_array_equal(obs.astype("f4"),raw[start:start+7,ids,5:8])
            records[end] = dict(fold=fold,missing=0,slots=len(times),matched=True)
    files = [path,ROOT/"daily.npy",ROOT/"sources.npz",*Path("data/raw").glob("copernicus*/*bob.nc")]
    report = dict(windows=records,sha256={f.as_posix():p.digest(f) for f in files},
                  era5="https://cds.climate.copernicus.eu/datasets/reanalysis-era5-single-levels",
                  vintage=None,first_publication=None)
    Path("phase9/evidence/reference.json").write_text(json.dumps(report,indent=1))
    print(len(records),"ERA5 matches")
