"""Paired, retrospective GFS vs ERA5 daily observations on F3 support."""
from datetime import datetime, timedelta, timezone
from pathlib import Path
import tempfile
import json
import numpy as np
import xarray as xr
from src.models.phase5_raw import wind, interpolate
from .gfs import fetch


def compare():
    base = datetime(2024,10,17,tzinfo=timezone.utc)
    times = [base+timedelta(hours=6*i) for i in range(28)]
    cache = Path(tempfile.gettempdir())/"pigt9weather"
    rows = [fetch(t,cache) for t in times]
    gfs = np.stack([r[0] for r in rows])
    with xr.open_dataset("data/raw/era5/era5_bob.nc") as ds:
        np.testing.assert_array_equal(ds.latitude,np.arange(20,9.9,-.25))
        np.testing.assert_array_equal(ds.longitude,np.arange(80,90.1,.25))
        era = ds.sel(valid_time=[t.replace(tzinfo=None) for t in times])[["u10","v10","msl"]].to_array().values.swapaxes(0,1)
    ids = np.load("data/phase5/B/F3/graph.npz")["indices"]
    weights = np.load("data/phase5/B/sources.npz")["era"][:,:,ids]

    def daily(a):
        u,v,p = a.transpose(1,0,2,3).reshape(3,7,4,41,41)
        speed,angle,*_ = wind(u,v,weights)
        return np.stack((speed,angle,interpolate(p,weights).mean(1)/100),-1)

    a,b = daily(gfs),daily(era)
    expected = np.load("data/phase5/B/daily.npy","r")
    start = (base.date()-datetime(2022,11,1).date()).days
    np.testing.assert_array_equal(b.astype("f4"),expected[start:start+7,ids,5:8])
    diff = a-b
    diff[...,1] = (diff[...,1]+180)%360-180
    delays = [(datetime.fromisoformat(r[1]["msl"]["modified"])-t).total_seconds()/3600 for t,r in zip(times,rows)]
    print(json.dumps(dict(days=7, nodes=len(ids), missing=[int((~np.isfinite(x)).sum()) for x in (gfs,era,a,b)],
          delay_hours=[min(delays),max(delays)],bias=diff.mean((0,1)).tolist(),
          mae=abs(diff).mean((0,1)).tolist(),p95_abs=np.percentile(abs(diff),95,axis=(0,1)).tolist(),
          gfs_speed_pressure_sd=a.std((0,1))[[0,2]].tolist(),era_speed_pressure_sd=b.std((0,1))[[0,2]].tolist()),indent=2))


if __name__=="__main__":
    compare()
