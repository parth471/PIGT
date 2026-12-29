"""Retrospective 2024 paired comparisons. No fitting. Run after collect."""
import csv
import json
from time import perf_counter
import numpy as np
import torch
from threadpoolctl import threadpool_limits
from .collect import CACHE, ENDS, cycles, fetch, Path
from .engine import Engine, p, ROOT, screen
from src.models.phase5_raw import wind, interpolate

OUT = Path("phase9/evidence")
SEASONS = ("winter","pre-monsoon","southwest","post-monsoon")


def metrics(a,b,j):
    err = a.astype(float)-b
    if j==6:
        err = (err+180)%360-180
    return dict(bias=err.mean(),mae=abs(err).mean(),rmse=np.sqrt(np.mean(err**2)),
                p50=np.percentile(abs(err),50),p95=np.percentile(abs(err),95),
                p99=np.percentile(abs(err),99))


def save(name,rows):
    with (OUT/(name+".csv")).open("w",newline="") as stream:
        writer = csv.DictWriter(stream,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run(ends):
    OUT.mkdir(exist_ok=True)
    p.seed_all(2)
    atmos,skill,physical,timing,manifest = [],[],[],[],{}
    raw = np.load(ROOT/"daily.npy","r")
    weights = np.load(ROOT/"sources.npz")["era"]
    engines = {}
    for end in ends:
        n = ENDS.index(end)
        fold = p.FOLDS[0 if n<5 else 1 if n<9 else 2]
        if fold not in engines:
            engines[fold] = Engine(fold,"cuda")
        e = engines[fold]
        ids = e.graph["indices"]
        times = cycles(end)
        day = str(times[-1].date())
        key = dict(day=day,season=SEASONS[n//3],fold=fold)
        batch = e.historical([day])
        x = batch["x"].copy()
        start = int((np.datetime64(day)-p.START).astype(int))
        truth = raw[np.ix_(start+np.array(p.H),ids)][:,:,:8]
        assert np.isfinite(truth).all()
        rows = []
        for t in times:
            if not (CACHE/t.strftime("%Y%m%d%H")/"source.json").exists():
                raise ValueError("Incomplete cache "+str(t))
            field,manifest[t.isoformat()] = fetch(t,CACHE)
            rows.append(field)
        w = weights[:,:,ids]
        u,v,pressure = np.stack(rows).transpose(1,0,2,3).reshape(3,7,4,41,41)
        speed,angle,*_ = wind(u,v,w)
        x[0,:,:,5:8] = np.stack((speed,angle,interpolate(pressure,w).mean(1)/100),-1)
        ref = batch["x"][0,:,:,5:8]
        np.testing.assert_array_equal(ref,raw[start-6:start+1,ids,5:8])
        lat,lon = e.graph["static"][:,1:].T
        for region,mask in dict(all=lat>0,NW=(lat>=15)&(lon<85),NE=(lat>=15)&(lon>=85),
                                SW=(lat<15)&(lon<85),SE=(lat<15)&(lon>=85)).items():
            for j in (5,6,7):
                a,b = x[0,:,mask,j],ref[:,mask,j-5].T
                assert a.shape==b.shape and np.isfinite(a+b).all()
                def spread(z):
                    if j==6:
                        return 1-abs(np.exp(1j*np.deg2rad(z.astype(float))).mean())
                    return z.std()
                atmos.append(dict(**key,region=region,target=p.TARGETS[j],count=a.size,missing=0,
                                  gfs_spread=spread(a),era_spread=spread(b),**metrics(a,b,j)))
        # One common persistence forecast, fixed to the ERA5 reference history.
        for source,inputs in [("ERA5",batch),("GFS",dict(batch,x=x))]:
            torch.cuda.reset_peak_memory_stats()
            tic = perf_counter()
            result = e.forecast("pigt_v3",**inputs)
            timing.append(dict(**key,source=source,seconds=perf_counter()-tic,
                               peak_bytes=torch.cuda.max_memory_allocated()))
            if source=="ERA5":
                index, = np.flatnonzero(np.load(p.OUT/fold/"issues.npy")==np.datetime64(day))
                expected = np.load(e.verify(p.OUT/fold/"pigt_v3_direct.npy"),"r")[index]
                delta = result["raw"][0].astype(float)-expected
                delta[...,6] = (delta[...,6]+180)%360-180
                assert (np.abs(delta).max((0,1))<=p.TOL).all()
                timing[-1]["max_error"] = abs(delta).max()
            for i,h in enumerate(p.H):
                physical.append(dict(**key,source=source,h=h,**screen(result["raw"][0,i])))
                for j,target in enumerate(p.TARGETS):
                    y = truth[i,:,j]
                    err = metrics(result["raw"][0,i,:,j],y,j)
                    preview = result["adjusted"]
                    adj = metrics(preview[0,i,:,j],y,j) if preview is not None else {}
                    base = metrics(batch["x"][0,-1,:,j],y,j)
                    skill.append(dict(**key,source=source,h=h,target=target,**err,
                                      persistence_mae=base["mae"],persistence_rmse=base["rmse"],
                                      preview_mae=adj.get("mae"),preview_rmse=adj.get("rmse")))
        print(day,timing[-1],flush=True)
    for name,table in zip(("atmosphere","skill","physical","timing"),(atmos,skill,physical,timing)):
        save(name,table)
    (OUT/"gfs.json").write_text(json.dumps(manifest,indent=1))


if __name__=="__main__":
    import sys
    with threadpool_limits(2):
        run(sys.argv[1:] or ENDS)
