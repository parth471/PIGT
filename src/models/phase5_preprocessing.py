"""Run with python -m src.models.phase5_preprocessing from the repository root."""
import csv
import json
from pathlib import Path
import shutil
import time

import numpy as np
import psutil
from scipy.spatial import cKDTree

from . import phase5_split_design as design
from .phase5_dataset import Phase5Dataset, manifest, transform
from .phase5_raw import CACHE, OUT, ROOT, START, DAYS, UNITS, build_raw, check, digest

SPLITS = ("train", "inner_validation", "outer_evaluation")
EXPECTED = np.array([1,1,1,1,8,4,4,4])


def save(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False)+"\n", encoding="utf8")


def table(name, rows):
    with (OUT/(name+".csv")).open("w", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def chunks(start, stop):
    for i in range(start, stop, 16):
        yield slice(i, min(stop, i+16))


def eligibility(raw, reference, stop):
    supported = np.zeros((raw.shape[1], 10), bool)
    for s in chunks(0, stop):
        supported[:,:8] |= np.isfinite(raw[s]).any(0)
        supported[:,8:] |= np.isfinite(reference[s]).any(0)
    return np.flatnonzero(supported.all(1))


def geometry(static, nodes, ids, bath_scale):
    xyz = static[ids]
    points = xyz[:,1:]
    check(len(ids) >= 9 and np.all(np.diff(nodes[ids]) > 0), "Invalid node population")
    tree = cKDTree(points)
    radii = tree.query(points, k=9)[0][:,-1]
    neighbors = []
    for i, candidates in enumerate(tree.query_ball_point(points, radii+1e-10)):
        others = np.array([j for j in candidates if j != i])
        squared = ((points[others]-points[i])**2).sum(1)
        neighbors.extend(others[np.lexsort((nodes[ids[others]], squared))[:8]])
    src = np.repeat(np.arange(len(ids)), 8)
    dst = np.array(neighbors)
    dy, dl = (points[dst]-points[src]).T
    distance = np.hypot(dy, dl)
    check(np.all(distance > 0) and np.all(src != dst), "Invalid graph")
    np.testing.assert_allclose(distance.reshape(-1,8)[:,-1], radii)
    dx = dl*np.cos(np.deg2rad((points[dst,0]+points[src,0])/2))
    length = np.hypot(dx, dy)
    gradients = np.column_stack([dx,dy]) / (4*length[:,None]**2)
    attrs = np.column_stack([dx/length, dy/length, length/length.mean(),
                             (1/length)/(1/length).mean(), (xyz[dst,0]-xyz[src,0])/bath_scale])
    return dict(indices=ids, nodes=nodes[ids], static=xyz, edge_index=np.stack([src,dst]),
                distance=distance, offsets=np.column_stack([dx,dy]),
                edge_attr=attrs.astype("f4"), grad_weights=gradients.astype("f4"))


def fit(raw, static, ids, stop, fold):
    """stop is exclusive, in daily indices. Each unique node-day counts once."""
    result = dict(fold=fold, wind="B", features_order=design.FEATURES, targets_order=design.FEATURES[:8])
    for name, start, end in [("features",0,stop-1), ("targets",7,stop), ("delta",8,stop)]:
        count = np.zeros(8, dtype=np.int64)
        mean = np.zeros(8)
        m2 = np.zeros(8)
        for s in chunks(start,end):
            block = raw[s,ids,:].astype(float)
            if name == "delta":
                block -= raw[s.start-1:s.stop-1,ids,:]
                block[...,6] = (block[...,6]+180)%360-180
            block = block.reshape(-1,8)
            n = np.isfinite(block).sum(0)
            total = count+n
            part = np.nansum(block,0)/np.maximum(n,1)
            diff = part-mean
            m2 += np.nansum((block-part)**2,0) + diff**2*count*n/np.maximum(total,1)
            mean += diff*n/np.maximum(total,1)
            count = total
        check(np.all(count > 0), "Empty training channel")
        scale = np.sqrt(m2/count)
        mean[6], scale[6] = 0, 1  # physical angle retained until circular adapter
        if name == "features":
            bath = static[ids,0]
            mean = np.r_[mean,bath.mean(),15,85,0,0]
            scale = np.r_[scale,bath.std(),5,5,1,1]
            count = np.r_[count,len(ids),0,0,0,0]
        scale[scale == 0] = 1
        result[name] = dict(start=str(START+start), end=str(START+end-1),
                            count=count.tolist(), offset=mean.tolist(), scale=scale.tolist())
    return result


def causal(raw, ids, stop, folder):
    """Only observed values reset age. Cross-sectional fallback never propagates."""
    age = np.lib.format.open_memmap(folder/"age.npy","w+","u1",(stop,len(ids),8))
    means = np.full((stop,8), np.nan, dtype="f4")
    elapsed = np.full((len(ids),8),8,dtype="u1")
    for t in range(stop):
        row = raw[t,ids,:]
        observed = np.isfinite(row)
        elapsed = np.where(observed, 0, np.minimum(elapsed+1,8)).astype("u1")
        code = elapsed.copy()
        for c in np.flatnonzero((elapsed == 8).any(0)):
            v = row[observed[:,c],c].astype(float)
            if len(v):
                if c == 6:
                    z = np.exp(1j*np.deg2rad(v)).mean()
                    if abs(z) >= 1e-6:
                        means[t,c] = np.degrees(np.angle(z)) % 360
                else:
                    means[t,c] = v.mean()
            code[elapsed[:,c] == 8,c] = 254 if np.isfinite(means[t,c]) else 255
        age[t] = code
    age.flush()
    np.save(folder/"means.npy", means)
    return age


def diagnostics(raw, ref, ids, fold, stop):
    for c, field in enumerate(["wind_speed","wind_direction"]):
        total = absolute = signed = maximum = 0
        for s in chunks(0, stop):
            diff = raw[s,ids,c+5].astype(float)-ref[s,ids,c]
            if c:
                diff = (diff+180)%360-180
            diff = diff[np.isfinite(diff)]
            if len(diff):
                total += len(diff)
                absolute += abs(diff).sum()
                signed += diff.sum()
                maximum = max(maximum, abs(diff).max())
        yield dict(fold=fold, field=field, unit=UNITS[c+5], paired_node_days=total,
                   mean_B_minus_A=signed/total, mean_absolute_difference=absolute/total,
                   maximum_absolute_difference=maximum)


def summarize(raw, samples, age, ids, fold, start, stop, label, reports, usable_days):
    # Each daily field counted once, including the initial context in its own row.
    counts = np.zeros((6,8), dtype=np.int64)
    usable = complete = valid = 0
    for t in range(start,stop):
        code = age[t]
        n = samples[t,ids,:]
        observed = np.isfinite(raw[t,ids,:])
        check(np.array_equal(observed, code == 0) and np.all(n <= EXPECTED)
              and np.all(~observed | (n == EXPECTED)), "Bad support")
        counts += np.array([(~observed).sum(0), ((n>0)&(n<EXPECTED)).sum(0),
                            ((code>0)&(code<=7)).sum(0), (code==254).sum(0),
                            (code==255).sum(0), (n==0).sum(0)])
        if t >= 7:
            supported = ~(age[t-7:t] == 255).any(axis=(0,2))
            mask = observed & supported[:,None]
            usable_days[t] = mask.any(0).all()
            usable += int(usable_days[t])
            complete += int(mask.all())
            valid += int(mask.sum())
    for c, field in enumerate(design.FEATURES[:8]):
        missing, partial, carried, spatial, unresolved, absent = counts[:,c]
        reports["missingness_report"].append(dict(fold=fold, period=label, field=field,
            node_days=len(ids)*(stop-start), missing=missing, partial=partial, no_samples=absent,
            carried=carried, same_day_mean=spatial, unresolved=unresolved))
    if label != "context":
        reports["preprocessing_summary"].append(dict(fold=fold, split=label,
            nominal=stop-start, usable=usable, complete=complete, valid_target_cells=valid,
            excluded_target_cells=(stop-start)*len(ids)*8-valid))


def validate_dataset(folder, fold, rows, raw, ids):
    for split in SPLITS:
        ds = Phase5Dataset.__new__(Phase5Dataset)
        ds.rows = [r for r in rows if r["fold"] == fold and r["split"] == split]
        ds._open(folder, fold, True)
        check(ds.graph["edge_index"].shape == (2,len(ids)*8), "Edge count")
        for i in range(len(ds)):
            example = ds[i]
            t = int((np.datetime64(example["target_date"])-START).astype(int))
            check(np.isfinite(example["x"][:,example["valid_inputs"]]).all(), "Bad inputs")
            valid = example["valid_targets"]
            check(np.isfinite(example["y"][valid]).all(), "Bad labels")
            check(bool(valid.any(0).all()) == (i in ds.usable_indices), "Support mismatch")
            if i not in (0,len(ds)-1):
                continue
            np.testing.assert_allclose(transform(example["y"], ds.stats["targets"], True),
                                       raw[t,ids,:], atol=1e-4)
            restored = transform(example["x"],ds.stats["features"],True)
            keep = ~example["imputed"]
            np.testing.assert_allclose(restored[:,:,:8][keep],raw[t-7:t,ids,:][keep],atol=1e-4)
            np.testing.assert_allclose(restored[0,:,8:11],ds.graph["static"],rtol=1e-5,atol=.001)


def process(folder, config, rows):
    reports = {k:[] for k in ("fold_scaler_metadata","fold_spatial_coverage",
                               "missingness_report","preprocessing_summary","wind_definition_comparison")}
    raw, ref, samples = [np.load(folder/(name+".npy"), mmap_mode="r")
                         for name in ("daily","reference_A","samples")]
    with np.load(folder/"sources.npz") as data:
        static, nodes = data["static"], data["nodes"]
    first = None
    for spec in config["folds"]:
        fold = spec["fold"]
        path = folder/fold
        path.mkdir(exist_ok=True)
        def day(key):
            return int((np.datetime64(spec[key])-START).astype(int))
        stop = day("train_end")+1
        ids = eligibility(raw,ref,stop)
        stats = fit(raw,static,ids,stop,fold)
        save(path/"scaler.json",stats)
        for kind in ("features","targets","delta"):
            params = stats[kind]
            for c, n in enumerate(params["count"]):
                reports["fold_scaler_metadata"].append(dict(fold=fold, kind=kind,
                    field=design.FEATURES[c], unit=UNITS[c], start=params["start"], end=params["end"],
                    observations=n, offset=params["offset"][c], scale=params["scale"][c]))
        graph = geometry(static,nodes,ids,stats["features"]["scale"][8])
        np.savez(path/"graph.npz", **graph)
        if first is None:
            first = ids
        reports["fold_spatial_coverage"].append(dict(fold=fold, static_cells=len(static),
            training_cutoff=spec["train_end"], nodes=len(ids), directed_edges=len(graph["distance"]),
            added_vs_F1=len(np.setdiff1d(ids,first)), removed_vs_F1=len(np.setdiff1d(first,ids))))
        end = day("outer_evaluation_end")+1
        age = causal(raw,ids,end,path)
        usable_days = np.zeros(end, dtype=bool)
        summarize(raw,samples,age,ids,fold,0,7,"context",reports,usable_days)
        for split in SPLITS:
            summarize(raw,samples,age,ids,fold,day(split+"_start"),day(split+"_end")+1,
                      split,reports,usable_days)
        np.save(path/"usable_days.npy",usable_days)
        reports["wind_definition_comparison"].extend(diagnostics(raw,ref,ids,fold,end))
        print(fold, len(ids), "nodes, validating lazy windows", flush=True)
        validate_dataset(folder,fold,rows,raw,ids)
    for name, content in reports.items():
        table(name,content)


def main():
    started = time.perf_counter()
    ram, disk = psutil.virtual_memory().available, shutil.disk_usage(ROOT).free
    check(ram >= 3*2**30 and disk >= 2*2**30, "Need 3 GiB available RAM and 2 GiB free disk")
    config = json.loads((OUT/"experiment_config.json").read_text())
    check(config == json.loads(json.dumps(design.config(), default=str)), "Changed experiment")
    with (OUT/"fold_boundaries.csv").open(newline="") as f:
        check(list(csv.DictReader(f)) == [{k:str(v) for k,v in r.items()} for r in design.folds()],
              "Changed boundaries")
    rows = manifest()
    outer = [r["target_date"] for r in rows if r["split"] == "outer_evaluation"]
    check(len(set(outer)) == len(outer) == 366, "Invalid outer dates")
    protocol = {name:digest(OUT/name) for name in ("experiment_config.json","fold_boundaries.csv",
                "fold_windows.csv","preprocessing_requirements.md")}
    CACHE.mkdir(parents=True,exist_ok=True)
    sources = build_raw(CACHE)
    print("Raw cache built",flush=True)
    process(CACHE,config,rows)
    files = {p.relative_to(CACHE).as_posix():dict(bytes=p.stat().st_size,sha256=digest(p))
             for p in sorted(CACHE.rglob("*")) if p.is_file()}
    mem = psutil.Process().memory_info()
    record = dict(scope=config["scope"],wind="B",cache=CACHE.relative_to(ROOT).as_posix(),
        sources=sources, protocol=protocol, files=files, features=config["features"],
        targets=config["targets"], units=UNITS, publication_time=None, ingestion_time=None,
        issue_time=None, source_vintage=None, nominal_origin="target date 00 UTC",
        code={p.name:digest(p) for p in Path(__file__).parent.glob("phase5_*.py")},
        available_ram_bytes=ram, free_disk_bytes=disk, total_bytes=sum(m["bytes"] for m in files.values()),
        peak_working_set_bytes=getattr(mem,"peak_wset",None), elapsed_seconds=time.perf_counter()-started)
    save(OUT/"preprocessing_manifest.json",record)
    print(record["total_bytes"],record["peak_working_set_bytes"],record["elapsed_seconds"])


if __name__ == "__main__":
    main()
