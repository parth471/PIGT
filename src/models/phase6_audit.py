"""Milestone 1. Inspect frozen inputs without computing any forecast scores."""
import csv
import json
import shutil
from time import perf_counter
import numpy as np
import psutil
import xarray as xr
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from . import phase5_queue as q, phase5_pigt_queue as p
from .phase5_preprocessing import geometry
from .phase5_queue import ROOT, OUT, require, read, sha
from .phase4_data import TARGETS, UNITS

DEST = ROOT/"results/phase6_spatial_extremes"
CACHE = ROOT/"data/phase5/B"
BASE = "0157f4741c9e76b17d46e7038ea140a1aa4f109d"
DIGEST = "e536a373564b439f7b911758208838881ba960ebfd05c5b9cf9c2d98d455a219"
START = np.datetime64("2022-11-01")


def validate_files(records):
    for row in records:
        path = ROOT/row["path"]
        require(path.stat().st_size == row["bytes"] and sha(path)==row["sha256"],
                "Damaged input "+str(path))


def inventories():
    path = OUT/"reproducibility_manifest.json"
    require(sha(path)==DIGEST,"Phase 5 inventory digest")
    five = read(path)
    four = read(OUT.parent/"phase4_reliability/reproducibility_manifest.json")
    group = {"phase4_files":four["files"],"phase4_inputs":four["inputs"],
             **{k:five[k] for k in ("publication","external","dependencies")}}
    allow = (OUT/"publication_allowlist.txt").read_text().splitlines()
    require(len(set(allow))==len(allow)==143 and set(allow)==
            {r["path"] for r in five["publication"]}|{path.relative_to(ROOT).as_posix()},
            "Publication membership")
    for rows in group.values():
        validate_files(rows)
    audit = read(OUT/"data_provenance.json")["sha256_working_tree"]
    require(len(audit)==23 and all(sha(ROOT/k)==v for k,v in audit.items()),"Audit hashes")
    return {k:len(v) for k,v in group.items()}


def graph_check(g):
    n = len(g["nodes"])
    src,dst = g["edge_index"]
    require(np.all((g["edge_index"]>=0)&(g["edge_index"]<n)) and
            np.all(src!=dst) and len(src)==8*n,"Invalid edges")
    adj = csr_matrix((np.ones(len(src)),(src,dst)),shape=(n,n))
    require(np.all(np.diff(adj.indptr)==8),"Duplicate or missing neighbors")
    return {k:int(connected_components(adj,connection=k,return_labels=False))
            for k in ("weak","strong")}


def geography():
    with xr.open_dataset(ROOT/"data/raw/copernicus_physics/bathymetry.nc") as z:
        require(z.deptho.dims==("latitude","longitude") and z.deptho.units=="m","Depth units")
        lat,lon,depth = z.latitude.values,z.longitude.values,z.deptho.values
    for a,start in [(lat,10),(lon,80)]:
        np.testing.assert_allclose(a,start+np.arange(121)/12,atol=3e-5,rtol=0)
    wet = np.isfinite(depth)&(depth>0)
    with xr.open_dataset(ROOT/"data/processed/merged_bob_daily.nc") as z:
        np.testing.assert_array_equal(z.latitude,lat)
        np.testing.assert_array_equal(z.longitude,lon)
        np.testing.assert_array_equal(z.land_mask,wet)
    nodes = np.flatnonzero(wet)
    i,j = np.unravel_index(nodes,depth.shape)
    static = np.column_stack((depth[i,j],lat[i],lon[j])).astype(float)
    with np.load(CACHE/"sources.npz") as z:
        np.testing.assert_array_equal(z["nodes"],nodes)
        np.testing.assert_array_equal(z["static"],static)
    graphs = {}
    for fold in q.FOLDS:
        with np.load(CACHE/fold/"graph.npz") as z:
            g = dict(z)
        scale = read(CACHE/fold/"scaler.json")["features"]["scale"][8]
        expected = geometry(static,nodes,g["indices"],scale)
        for key,v in expected.items():
            np.testing.assert_array_equal(g[key],v)
        require(len(g["nodes"])==12225,"Ocean support")
        if graphs:
            for key in ("nodes","indices","static","edge_index"):
                np.testing.assert_array_equal(g[key],graphs["F1"][key])
        graphs[fold] = g
    d,y,x = graphs["F1"]["static"].T
    info = dict(grid="121 x 121",grid_step_degrees=1/12,wet=int(wet.sum()),
                dry_or_missing=int((~wet).sum()),excluded=int(wet.sum()-len(d)),
                nodes=len(d),min_lat=float(y.min()),max_lat=float(y.max()),
                min_lon=float(x.min()),max_lon=float(x.max()),depth_min_m=float(d.min()),
                depth_max_m=float(d.max()),edges=len(g["distance"]),**graph_check(g))
    return graphs,info


def calendar(parts):
    np.testing.assert_array_equal(np.concatenate(parts),
        np.arange("2024-01-01","2025-01-01",dtype="datetime64[D]"))


def training_dates(rows,fold,usable):
    dates = np.array([r["target_date"] for r in rows if r["fold"]==fold and
                      r["split"]=="train"],dtype="datetime64[D]")
    ix = (dates-START).astype(int)
    require(len(ix)>0 and np.all(np.diff(ix)==1) and ix.min()>=7 and ix.max()<len(usable),
            "Training calendar")
    return ix[usable[ix]]


def support(raw,ix,ids):
    counts = np.zeros((len(ids),8),dtype=int)
    joint = np.zeros(len(ids),dtype=int)
    for t in ix:
        observed = np.isfinite(raw[t,ids])
        counts += observed
        joint += observed.all(1)
    return dict(days=len(ix),first=str(START+int(ix[0])),last=str(START+int(ix[-1])),
                minimum_per_node=counts.min(0).tolist(),joint_min=int(joint.min()))


def experiments(graphs):
    cfg = p.plan()
    require(cfg["targets"]==TARGETS and cfg["units"]==UNITS and cfg["nodes"]==12225
            and cfg["wind"]=="B" and cfg["seed"]==42,"Protocol")
    refs = p.references(cfg)
    frozen = read(OUT/"statistical_analysis_config.json")["manifest_sha256"]
    with (OUT/"fold_windows.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    raw = np.load(CACHE/"daily.npy",mmap_mode="r")
    require(raw.shape==(792,12402,8),"Daily cache")
    runs,dates,folds = [],[],{}
    scan = 0
    for fold in q.FOLDS:
        g = graphs[fold]
        ids = g["indices"]
        usable = np.load(CACHE/fold/"usable_days.npy")
        ix = training_dates(rows,fold,usable)
        outer = np.array([r["target_date"] for r in rows if r["fold"]==fold and
                          r["split"]=="outer_evaluation"],dtype="datetime64[D]")
        require(len(ix)==cfg["counts"][fold][0] and len(outer)==cfg["counts"][fold][2]
                and START+int(ix[-1])<outer[0],"Fold support")
        dates.append(outer)
        folds[fold] = dict(train=support(raw,ix,ids),outer=support(raw,(outer-START).astype(int),ids))
        for name in (*q.MODELS,p.MODEL):
            path = p.BASE/fold if name==p.MODEL else q.folder(fold,name)
            record = p.verify(path,fold,refs[fold]) if name==p.MODEL else read(path/"complete.json")
            digest = sha(path/"complete.json")
            require(digest==frozen[fold+"/"+name] and len(record["files"])==20,"Completion")
            require(read(path/"config.json")["plan"]==(cfg if name==p.MODEL else q.plan()),"Plan")
            np.testing.assert_array_equal(np.load(path/"nodes.npy"),g["nodes"])
            def array(key):
                return np.load(path/"outer_evaluation"/(key+".npy"),mmap_mode="r")
            np.testing.assert_array_equal(array("dates"),outer)
            a,y,v = map(array,("predictions","truth","valid"))
            require(a.shape==y.shape==v.shape==(len(outer),12225,8) and v.dtype==bool,
                    "Outer arrays")
            start = perf_counter()
            for k in range(0,len(a),7):
                require(np.isfinite(a[k:k+7]).all(),"Nonfinite forecast")
            scan += perf_counter()-start
            require(v.all(),"Unexpected missing outer support")
            if name=="persistence":  # aligned truth and mask hashes already checked for all runs
                for day,t in enumerate((outer-START).astype(int)):
                    np.testing.assert_array_equal(y[day],raw[t,ids])
            files = {k:dict(bytes=(path/k).stat().st_size,sha256=h)
                     for k,h in record["files"].items()}
            runs.append(dict(fold=fold,model=name,path=path.relative_to(ROOT).as_posix(),
                             completion_sha256=digest,files=files))
    calendar(dates)
    return runs,folds,scan

EVENTS = [
    ("High SST","sst","Upper tail of daily SST","Short baseline cannot establish marine heatwaves"),
    ("Salinity anomaly","salinity","Two tails around training median","Seasonality and freshwater influence"),
    ("Strong currents","u_current + v_current","Upper tail of hypot(u,v)","Require both components"),
    ("High waves","swh","Upper tail of daily significant height","Daily means suppress peaks"),
    ("Strong winds","wind_speed","Upper tail of daily speed","No gust or cyclone attribution"),
    ("Direction error","wind_direction + wind_speed","Shortest arc conditional on observed strong winds","Exclude undefined or calm directions"),
    ("Low pressure","pressure","Lower tail of daily hPa","No storm identity"),
    ("Compound","wind_speed + swh + pressure","Same node and day joint tails","Check sparse independent episodes")]


def raw_sources():
    result = {}
    for file in sorted((ROOT/"data/raw").rglob("*.nc")):
        with xr.open_dataset(file) as ds:
            time = next((k for k in ("time","valid_time") if k in ds),None)
            result[file.relative_to(ROOT).as_posix()] = dict(
                variables={k:v.attrs.get("units","unknown") for k,v in ds.data_vars.items()},
                dimensions=dict(ds.sizes),dates=[str(ds[time].values[i]) for i in (0,-1)] if time else [],
                latitude=[float(ds.latitude.min()),float(ds.latitude.max())],
                longitude=[float(ds.longitude.min()),float(ds.longitude.max())])
    return result


def budget(runs,scan):
    ram = psutil.virtual_memory()
    files = [item for run in runs for item in run["files"].items()]
    # Time a synthetic quantile workload only. No event cutoffs fitted.
    probe = np.random.default_rng(42).random((613,512,8),dtype=np.float32)
    start = perf_counter()
    np.quantile(probe,[.05,.95],axis=0)
    quant = perf_counter()-start
    return [
        ("RAM_total",ram.total,"bytes","psutil"),
        ("RAM_available",ram.available,"bytes","snapshot"),
        ("disk_free",shutil.disk_usage(ROOT).free,"bytes","workspace volume"),
        ("manifest_files",sum(v["bytes"] for _,v in files),"bytes","360 existing files"),
        ("outer_arrays",sum(v["bytes"] for k,v in files if k.startswith("outer_evaluation/")
          and k.split("/")[1] in ("truth.npy","predictions.npy","valid.npy")),"bytes","existing"),
        ("forecast_chunk",7*12225*8*4,"bytes","7 float32 days for one model"),
        ("daily_node_mask",366*12225,"bytes","one bool event"),
        ("all_node_summaries",6*3*12225*8*3*8,"bytes","three float64 accumulators"),
        ("forecast_scan",scan,"seconds","measured warm mmap finite scan of 18 prediction arrays"),
        ("quantile_probe",quant,"seconds","synthetic 613 x 512 x 8 two tails"),
        ("spatial_projection",scan*30,"seconds","30 equivalent warm scans assumed"),
        ("event_projection",scan*60+quant*24*3,"seconds","60 scans and 24 quantile tiles per fold")]


def table(name,header,rows):
    with (DEST/name).open("w",encoding="utf8",newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(header)
        writer.writerows(rows)


def run():
    counts = inventories()
    print("Verified inventories",counts,flush=True)
    graphs,geo = geography()
    runs,folds,scan = experiments(graphs)
    sources = raw_sources()
    require(len(runs)==18 and all(f[s]["joint_min"]==f[s]["days"]
            for f in folds.values() for s in ("train","outer")),"Incomplete joint support")
    obj = dict(phase5_commit=BASE,phase5_inventory_sha256=DIGEST,verified=counts,
               historical_audit=23,configuration="B",seed=42,targets=TARGETS,units=UNITS,
               spatial=geo,folds=folds,raw=sources,experiments=runs)
    DEST.mkdir(exist_ok=True)
    (DEST/"scientific_artifact_inventory.json").write_text(
        json.dumps(obj,indent=2,allow_nan=False)+"\n",encoding="utf8")
    table("spatial_metadata_inventory.csv",["field","value","source"],
          [(k,v,"bathymetry.nc and fold graph.npz") for k,v in geo.items()]+[
          ("node_order","ascending row-major grid IDs","nodes.npy and sources.npz"),
          ("land_mask","1 = water, 0 = other","merged_bob_daily.nc vs deptho"),
          ("coastline","no validated vector layer","local data audit"),
          ("distance_to_coast","unavailable","graph distances are angular neighbor distances")])
    table("extreme_event_feasibility.csv",["candidate","required_fields","proposal","limitation",
          "usable_train_days_F1_F2_F3","outer_days","status"],
          [(*row,"369/490/613",366,"joint observations available, event counts untested")
           for row in EVENTS])
    table("phase6_compute_budget.csv",["metric","value","unit","basis"],budget(runs,scan))
    print("Verified 18 runs and 366 dates. Wrote four audit tables.")


if __name__=="__main__":
    run()
