"""Isolated source staging. Never registered as a serving backend."""
from datetime import datetime, timezone, timedelta
from pathlib import Path
import json
import numpy as np
import xarray as xr
from src.models.phase5_raw import stencil, interpolate, wind
from .engine import UNITS, p
from .gfs import fetch
from .marine import PRODUCTS

FIELDS = ("thetao","so","uo","vo","VHM0")


def download(dataset_id, variables, start, end, published, cache, revision):
    """Use an authenticated Copernicus Marine Toolbox with a reviewed dataset ID."""
    import copernicusmarine
    if list(variables)!=PRODUCTS.get(dataset_id) or not revision:
        raise ValueError("Expected reviewed version and ocean variables")
    if published.tzinfo!=timezone.utc or published>datetime.now(timezone.utc):
        raise ValueError("Invalid publication")
    if not timedelta(0)<=datetime.fromisoformat(str(end))-datetime.fromisoformat(str(start))<timedelta(days=7):
        raise ValueError("Request a single seven-day window or less")
    spec = dict(dataset_id=dataset_id, dataset_version=revision, variables=list(variables),
                minimum_longitude=79.9, maximum_longitude=90.1, minimum_latitude=9.9,
                maximum_latitude=20.1, start_datetime=start, end_datetime=end)
    if "VHM0" not in variables:
        spec.update(minimum_depth=0, maximum_depth=1)
    Path(cache).mkdir(exist_ok=True,parents=True)
    import hashlib
    import shutil
    key = hashlib.sha256(json.dumps([spec,published],default=str).encode()).hexdigest()
    folder = Path(cache)/key
    if (folder/"receipt.json").exists():
        if p.digest(folder/"input.nc")!=json.loads((folder/"receipt.json").read_text())["sha256"]:
            raise ValueError("Cache corruption")
        return folder/"input.nc"
    if shutil.disk_usage(cache).free<2e9 or sum(f.stat().st_size for f in Path(cache).rglob("input.nc*"))>250e6:
        raise ValueError("Storage budget")
    folder.mkdir()
    copernicusmarine.subset(**spec,output_directory=str(folder),output_filename="input.nc",raise_if_updating=True)
    path = folder/"input.nc"
    record = dict(spec=spec, kind="unverified", published=published.isoformat(), received=datetime.now(timezone.utc).isoformat(),
                  sha256=p.digest(path))
    (folder/"receipt.json").write_text(json.dumps(record,default=str))
    return path


def validate_receipt(record,sha,days,asof):
    spec = record["spec"]
    if (record.get("kind")!="analysis" or not record.get("publication_evidence")
            or not spec.get("dataset_version") or spec.get("variables")!=PRODUCTS.get(spec["dataset_id"])
            or record["sha256"]!=sha):
        raise ValueError("Unverified analysis lineage")
    pub,received = [datetime.fromisoformat(record[k]) for k in ("published","received")]
    complete = datetime.fromisoformat(str(days[-1])).replace(tzinfo=timezone.utc)+timedelta(days=1)
    if any(t.tzinfo!=timezone.utc for t in (pub,received,asof)) or not complete<=pub<=received<=asof:
        raise ValueError("Late or premature analysis publication")


def ocean(paths, days, coords, asof=None):
    fields, sources = [], {}
    for i,key in enumerate(FIELDS):
        path = Path(paths[key])
        if path not in sources:
            sha = p.digest(path)
            if asof is not None:
                record = json.loads((path.parent/"receipt.json").read_text())
                validate_receipt(record,sha,days,asof)
                sources[path] = record
            else:
                sources[path] = dict(sha256=sha)
        if asof is not None and key not in sources[path]["spec"]["variables"]:
            raise ValueError("Unlisted variable")
        with xr.open_dataset(path) as ds:
            step = 3 if key=="VHM0" else 24
            slots = (days[:,None]+np.arange(0,24,step).astype("timedelta64[h]")).ravel()
            if not ds.indexes["time"].is_unique or not np.isin(slots,ds.time.values).all():
                raise ValueError("Missing or duplicate ocean slots")
            v = ds[key].sel(time=slots)
            if v.attrs.get("units")!=UNITS[i]:
                raise ValueError("Ocean unit mismatch")
            if step==24:
                if v.depth.size!=1 or abs(v.depth.item()-.494025)>1e-5:
                    raise ValueError("Wrong surface layer")
                v = v.isel(depth=0).transpose("time","latitude","longitude")
                lat,lon = [ds.indexes[k].get_indexer(c,method="nearest",tolerance=1e-5)
                           for k,c in zip(("latitude","longitude"),coords.T)]
                if min(lat.min(),lon.min())<0:
                    raise ValueError("Physics grid mismatch")
                fields.append(v.values[:,lat,lon])
            else:
                a = interpolate(v.transpose("time","latitude","longitude").values.astype("f4"),stencil(ds,coords))
                fields.append(a.reshape(len(days),8,-1).mean(1))
    return np.stack(fields,-1), {str(k):v for k,v in sources.items()}


def stage(engine, last_day, paths, cache, *, asof=None):
    """Without asof, create a retrospective comparison only. No model is invoked."""
    days = np.datetime64(last_day,"D")+np.arange(-6,1)
    start = datetime.fromisoformat(str(days[0])).replace(tzinfo=timezone.utc)
    if asof is not None and (asof.tzinfo!=timezone.utc or asof>datetime.now(timezone.utc)
                             or not start+timedelta(days=7)<=asof<start+timedelta(days=13)):
        raise ValueError("Incomplete or future UTC day")
    coords = engine.graph["static"][:,1:]
    water, sources = ocean(paths,days,coords,asof)
    rows, weather = [], {}
    for i in range(28):
        t = start+timedelta(hours=i*6)
        values, info = fetch(t,cache)
        if asof is not None:
            for item in info.values():
                modified,received = [datetime.fromisoformat(item[k]) for k in ("modified","received")]
                if not t<=modified<=received<=asof:
                    raise ValueError("Unavailable atmospheric cycle")
        weather[t.isoformat()] = info
        rows.append(values)
    grid = xr.Dataset(coords=dict(latitude=np.arange(20,9.9,-.25),longitude=np.arange(80,90.1,.25)))
    weights = stencil(grid,coords)
    u,v,pressure = np.stack(rows).transpose(1,0,2,3).reshape(3,7,4,41,41)
    speed,angle,*_ = wind(u,v,weights)
    x = np.empty((1,7,len(coords),13),dtype="f4")
    x[0,:,:,:5] = water
    x[0,:,:,5:8] = np.stack((speed,angle,interpolate(pressure,weights).mean(1)/100),-1)
    x[0,:,:,8:11] = engine.graph["static"]
    x[0,:,:,11:] = p.calendar((days-p.START).astype(int))[:,None,:]
    data = dict(x=x, dates=days[None], nodes=engine.nodes.copy(), features=engine.features, units=UNITS)
    engine.validate(**data)
    return data, dict(history_start=str(days[0]),history_end=str(days[-1]),
                      latest_ocean_analysis=str(days[-1]) if asof is not None else None,
                      latest_atmospheric_analysis=t.isoformat(),scope="retrospective" if asof is None else "staging",
                      asof=str(asof), ocean=sources, gfs=weather, fold=engine.fold)
