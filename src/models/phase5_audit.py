"""Read-only diagnostics for the local historical artifacts. Print JSON, never save arrays."""
from pathlib import Path
import json
import pickle
import hashlib
import subprocess
import numpy as np
import pandas as pd
import sklearn
import torch
import xarray as xr

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
FINAL = DATA / "final"


def array(name):
    return np.load(FINAL / (name + ".npy"), mmap_mode="r", allow_pickle=False)


def inspect():
    meta = json.loads((FINAL/"metadata.json").read_text())
    names = meta["target_order"]
    mask = array("node_mask")
    dates = pd.date_range(**meta["time_range"])
    n = int(mask.sum())
    out = {"calendar": meta["time_range"], "nodes": n, "files": {}}
    raw = {}
    for p in DATA.rglob("*.nc"):
        raw[p.stem] = p
        with xr.open_dataset(p) as ds:
            info = dict(variables=list(ds.data_vars), dimensions=dict(ds.sizes),
                        bounds=[float(op(ds[k].values)) for k in ("latitude","longitude")
                                for op in (np.min,np.max)])
            for key in ("valid_time","time"):
                if key in ds:
                    dt = pd.DatetimeIndex(ds[key].values)
                    info.update(start=str(dt[0]), end=str(dt[-1]), days=len(dt.normalize().unique()),
                                step_hours=np.unique(np.diff(dt.values)/np.timedelta64(1,"h")).tolist())
            out["files"][p.relative_to(ROOT).as_posix()] = info

    # Only unpickle the exact repository LFS artifact.
    path = FINAL/"feature_scaler.pkl"
    pointer = subprocess.check_output(["git","show","HEAD:data/final/feature_scaler.pkl"], cwd=ROOT)
    blob = path.read_bytes()
    digest = hashlib.sha256(blob).hexdigest()
    if ("oid sha256:"+digest).encode() not in pointer:
        raise ValueError("Scaler differs from the repository LFS pointer")
    scales = pickle.loads(blob)
    out["scaler"] = dict(sha256=digest, sklearn_installed=sklearn.__version__,
                         saved_version_string_1_7_2=b"1.7.2" in blob,
                         samples={group:{k:int(v.n_samples_seen_) for k,v in values.items()
                                         if hasattr(v,"n_samples_seen_")} for group,values in scales.items()})
    for name in names:
        f, t = (scales[k][name] for k in ("features","targets"))
        np.testing.assert_array_equal(f.mean_, t.mean_)
        np.testing.assert_array_equal(f.scale_, t.scale_)

    first = array("X_train")[0]
    static = first[0,:,8:11]
    # Validate windows against prior targets, not against dates alone.
    prev = first[:,:,:8].copy()
    offset = 7
    checked = {}
    calendar_error = 0.
    for split in ("train","val","test"):
        x, y = array("X_"+split), array("Y_"+split)
        if x.shape != (len(y),7,n,13) or y.shape != (meta["n_sequences"][split],n,8):
            raise ValueError(split)
        for i, window in enumerate(x):
            if not np.isfinite(window).all() or not np.isfinite(y[i]).all():
                raise ValueError("Invalid window")
            np.testing.assert_array_equal(window[:,:,:8],prev)
            if not (window[:,:,8:11] == static).all():
                raise ValueError("Nonstatic spatial channels")
            doy = dates[offset+i-7:offset+i].dayofyear.to_numpy()
            for j, fn in enumerate((np.sin,np.cos)):
                sc = scales["features"][meta["feature_order"][11+j]]
                expected = (fn(2*np.pi*doy/365.25)-sc.mean_[0])/sc.scale_[0]
                calendar_error = max(calendar_error,float(abs(window[:,:,11+j]-expected[:,None]).max()))
            prev[:-1] = prev[1:]
            prev[-1] = y[i]
        checked[split] = [str(dates[offset].date()),str(dates[offset+len(y)-1].date()),len(y)]
        offset += len(y)
    out.update(targets=checked,calendar_max_error=calendar_error,static_constant=True)
    ys = [row for split in checked for row in array("Y_"+split)]
    with xr.open_dataset(raw["merged_bob_daily"]) as ds:
        np.testing.assert_array_equal(ds.time.values, dates.values)
        ocean = ds.land_mask.values == 1
        masks = {k:ocean.copy() for k in (554,556,674,792)}
        out["merged"] = {}
        for j,name in enumerate(names):
            sums = np.zeros(2)
            maximum = 0.
            sc = scales["targets"][name]
            for i in range(0,len(dates),24):
                block = ds[name].isel(time=slice(i,i+24)).values
                if j < 5:
                    for cutoff in masks:
                        if i < cutoff:
                            masks[cutoff] &= np.isfinite(block[:cutoff-i]).all(0)
                a = block[:,mask].astype(float)
                if i < 554:
                    train = a[:554-i]
                    sums += [train.sum(),(train**2).sum()]
                # Compare the saved physical record with every normalized label.
                z = (a-sc.mean_[0])/sc.scale_[0]
                for k in range(len(a)):
                    day = i+k
                    source = first[day,:,j] if day<7 else ys[day-7][:,j]
                    maximum = max(maximum,float(abs(z[k]-source).max()))
            mean, second = sums/(554*n)
            out["merged"][name] = dict(max_z_error=maximum,mean_error=float(mean-sc.mean_[0]),
                std_error=float(np.sqrt(second-mean**2)-sc.scale_[0]))
        np.testing.assert_array_equal(masks[792],mask)
        out["mask"] = dict(static_ocean=int(ocean.sum()), complete={k:int(v.sum()) for k,v in masks.items()},
                           train_only_extra=int((masks[556]&~mask).sum()))
        lat,lon = np.where(mask)
        coords = []
        for k,idx in [("latitude",lat),("longitude",lon)]:
            v = ds[k].values[idx]
            np.testing.assert_array_equal(v,array("node_"+k[:3]))
            coords.append(v)
        with xr.open_dataset(raw["bathymetry"]) as bath:
            np.testing.assert_array_equal(bath.deptho.values,ds.bathymetry.values)
            sc = scales["features"]["bathymetry"]
            out["bath_max_z_error"] = float(abs((bath.deptho.values[mask]-sc.mean_[0])/sc.scale_[0]-static[:,0]).max())
        for j,k in enumerate(("latitude","longitude")):
            sc = scales["features"][k]
            np.testing.assert_allclose(static[:,j+1],2*(coords[j]-sc["min"])/(sc["max"]-sc["min"])-1,atol=1e-6)
        out["raw_checks"] = raw_checks(raw,ds,mask)
    graph = torch.load(DATA/"graph/graph.pt",weights_only=True,map_location="cpu")
    i,j = graph["edge_index"].numpy()
    dist = np.hypot(coords[0][i]-coords[0][j],coords[1][i]-coords[1][j])
    out["graph"] = dict(k=int(graph["k"]), edges=len(i), self_edges=int((i==j).sum()),
                        degree=np.unique(np.bincount(i,minlength=n)).tolist(),
                        max_distance_error=float(abs(graph["edge_attr"].numpy().ravel()-dist).max()))
    return out

def raw_checks(raw,ds,mask):
    counts = {}
    for file,source,name in [("thetao","thetao","sst"),("so","so","salinity"),
                             ("currents","uo","u_current"),("currents","vo","v_current")]:
        with xr.open_dataset(raw[file+"_bob"]) as z:
            v = z[source].isel(depth=0).sel(time=slice("2022-11-01","2024-12-31"))
            for key in ("time","latitude","longitude"):
                np.testing.assert_array_equal(v[key].values,ds[key].values)
            missing, diff = 0, 0.
            for i in range(0,792,32):
                a = v[i:i+32].values[:,mask]
                missing += int(np.isnan(a).sum())
                diff = max(diff,float(np.nanmax(abs(a-ds[name][i:i+32].values[:,mask]))))
            counts[name] = dict(missing=missing,max_difference=diff)
    with xr.open_dataset(raw["vhm0_bob"]) as wave:
        # Test missingness of the four bounding source cells for every retained point.
        ii,jj = np.where(mask)
        ix = np.searchsorted(wave.latitude.values,ds.latitude.values[ii]).clip(1,len(wave.latitude)-1)
        iy = np.searchsorted(wave.longitude.values,ds.longitude.values[jj]).clip(1,len(wave.longitude)-1)
        empty, partial, varying = 0,0,0
        initial = np.isfinite(wave.VHM0[0].values)
        for i in range(0,792,16):
            a = wave.VHM0[max(i*8-1,0):(i+16)*8-1].values
            varying += int((np.isfinite(a)!=initial).sum())
            if i==0:
                a = np.concatenate([a[:1],a])
            valid = np.isfinite(a.reshape(-1,8,121,121)).sum(1)
            support = np.minimum.reduce([valid[:,ix-u,iy-v] for u in (0,1) for v in (0,1)])
            empty += int((support==0).sum())
            partial += int(((support>0)&(support<8)).sum())
        counts["wave"] = dict(empty_stencils=empty,partial_stencils=partial,
                              mask_changes=varying,first_day_samples=7)
    with xr.open_dataset(raw["era5_bob"]) as era:
        era = era.sel(valid_time=slice("2022-11-01","2024-12-31"))
        counts["era_missing"] = {k:int(era[k].isnull().sum()) for k in ("u10","v10","msl")}
        # Diagnostic comparisons at coincident source points only, no regridding.
        ids = [np.where(np.isin(ds[k],era[k]))[0] for k in ("latitude","longitude")]
        yy,xx = np.where(mask[np.ix_(*ids)])
        lat,lon = ids[0][yy],ids[1][xx]
        iy,ix = [pd.Index(era[k].values).get_indexer(ds[k].values[indices])
                 for k,indices in zip(("latitude","longitude"),(lat,lon))]
        u,v = [era[k].values[:,iy,ix].reshape(792,4,-1) for k in ("u10","v10")]
        speed = ds.wind_speed.isel(latitude=xr.DataArray(lat,dims="point"),
                                    longitude=xr.DataArray(lon,dims="point")).values
        counts["wind"] = dict(points=len(lat),
            legacy_mae=float(abs(speed-np.hypot(u.mean(1),v.mean(1))).mean()),
            current_mae=float(abs(speed-np.hypot(u,v).mean(1)).mean()))
        # Probe one interior off-grid point per day, using its four source neighbours.
        # This distinguishes interpolation of angles from interpolation of components.
        assert era.latitude[0] > era.latitude[-1] and era.longitude[0] < era.longitude[-1]
        y,x = next((i,j) for i,j in zip(*np.where(mask)) if i%3 and j%3 and i>50 and j>50)
        phi, lam = float(ds.latitude[y]),float(ds.longitude[x])
        i = np.searchsorted(-era.latitude.values,-phi)-1
        j = np.searchsorted(era.longitude.values,lam)-1
        fy = (float(era.latitude[i])-phi)/.25
        fx = (lam-float(era.longitude[j]))/.25
        weights = np.outer([1-fy,fy],[1-fx,fx])
        def spatial(a):
            return (a*weights).sum((1,2))
        def direction(u,v):
            return (180+np.degrees(np.arctan2(u,v)))%360
        u,v = [era[k][:,i:i+2,j:j+2].values.reshape(792,4,2,2).mean(1) for k in ("u10","v10")]
        actual = ds.wind_direction[:,y,x].values
        counts["direction_probe"] = dict(lat=phi,lon=lam)
        for key,pred in [("legacy",spatial(direction(u,v))),("current",direction(spatial(u),spatial(v)))]:
            err = abs((actual-pred+180)%360-180)
            counts["direction_probe"][key] = dict(mean_deg=float(err.mean()),max_deg=float(err.max()))
    return counts


def training_records():
    rows = []
    for folder in ("phase1_ablations/experiments/05_without_linear_skip", "phase3_baselines/experiments"):
        for p in sorted((ROOT/"results"/folder).rglob("history.json")):
            history = json.loads(p.read_text())
            done = json.loads((p.parent/"done.json").read_text())
            best = min(history["history"],key=lambda row:row["validation"]["loss"])
            if best["epoch"] != done["best_epoch"]:
                raise ValueError(p)
            rows.append(dict(model=p.parent.parent.name,seed=history["seed"],
                             windows=history["train_windows"],best_validation_epoch=best["epoch"],
                             seconds=done.get("seconds",done.get("training_seconds"))))
    return rows


if __name__ == "__main__":
    print(json.dumps(dict(inspect(),training=training_records()),indent=2))
