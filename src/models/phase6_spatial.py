"""Phase 6 descriptive spatial analysis. No event selection or inference."""
import csv
from pathlib import Path
import numpy as np
import pandas as pd
from . import phase6_protocol as p
from .phase5_queue import FOLDS, OUT, ROOT, read, write, sha, require
from .phase6_audit import TARGETS, UNITS, DEST

DATA = p.DATA/"spatial"
MODELS = (*p.a.q.MODELS,p.a.p.MODEL)
SCOPES = (*FOLDS,"pooled")
REGIONS = list(p.r.RULES)
WEIGHTS = ["cosine","equal"]
FIELDS = ["absolute_sum","squared_sum","valid_weight"]
NODE = ["mae","rmse","bias","skill_pct","count"]


def verify():
    graphs,digest = p.verify()
    cfg = read(DEST/"phase6_experiment_config.json")
    require(cfg["audit_sha256"]==digest and cfg["region_rules"]==p.r.RULES and
            cfg["calendar_sha256"]==sha(OUT/"fold_windows.csv") and
            read(DEST/"statistical_analysis_config.json")==p.STATS,"Frozen configuration")
    inv = read(DEST/"extreme_threshold_inventory.json")
    require(set(inv)==set(FOLDS),"Missing fold")
    for fold in FOLDS:
        d = p.DATA/fold
        for key in ["nodes","thresholds","counts","dates","train_dates",*p.e.LEVELS]:
            require(p.record(d/(key+".npy"))==inv[fold][key],"Frozen array "+key)
        np.testing.assert_array_equal(graphs[fold]["nodes"],np.load(d/"nodes.npy"))
        source = p.folder(fold,"persistence")/"outer_evaluation"
        for k in ("truth","dates","valid"):
            require(sha(source/(k+".npy"))==inv[fold]["shared_observations"][k],"Alignment")
        np.testing.assert_array_equal(np.load(d/"dates.npy"),np.load(source/"dates.npy"))
    g = graphs["F1"]
    static = g["static"]
    area,masks = p.r.regions(static)
    cosine = np.cos(np.deg2rad(static[:,1]))
    np.testing.assert_allclose(area/area.sum(),cosine/cosine.sum())
    with (DEST/"spatial_regions.csv").open() as stream:
        require(list(csv.reader(stream))[1:]==[list(z) for z in p.r.RULES.items()],"Regions")
    with (DEST/"regional_support.csv").open() as stream:
        require(list(csv.reader(stream))[1:]==[list(map(str,row)) for row in
                p.r.describe(static,area,masks)],"Regional support")
    keep = np.array(list(masks.values()))
    return g,np.stack([keep*cosine,keep.astype(float)])


def ratio(n,d):
    return np.divide(n,d,out=np.full(np.broadcast_shapes(np.shape(n),np.shape(d)),np.nan),where=d>0)


def metrics(s):
    return ratio(s[...,0],s[...,2]),np.sqrt(ratio(s[...,1],s[...,2]))


def skill(a,ref):
    return 100*(1-ratio(a,ref))


def accumulate(pred,truth,valid,weights,chunk):
    """Node sums plus date by weighting by region by target by statistic."""
    n,k,t = pred.shape
    sums = np.zeros((k,t,5))
    daily = np.empty((n,*weights.shape[:2],t,3))
    w = weights.reshape(-1,k)
    for start in range(0,n,chunk):
        sl = slice(start,start+chunk)
        ok = valid[sl]
        diff = np.where(ok,pred[sl].astype(float)-truth[sl],0.)
        require(np.isfinite(diff).all(),"Nonfinite valid residual")
        diff[...,6] = (diff[...,6]+180)%360-180
        for j,v in enumerate((np.abs(diff),np.square(diff),ok.astype(float))):
            sums[...,j] += v.sum(0)
            daily[sl,...,j] = (w@v).reshape(len(v),*weights.shape[:2],t)
        angle = np.deg2rad(diff[...,6])
        diff[...,6] = np.sin(angle)
        sums[...,3] += diff.sum(0)
        sums[:,6,4] += (np.cos(angle)*ok[...,6]).sum(0)
    return sums,daily


def node_metrics(s,reference):
    mae,rmse = metrics(s)
    bias = ratio(s[...,3],s[...,2])
    sin,cos = s[:,6,3],s[:,6,4]
    bias[:,6] = np.where(np.hypot(sin,cos)>1e-12*s[:,6,2],
                         np.rad2deg(np.arctan2(sin,cos)),np.nan)
    return np.stack([mae,rmse,bias,skill(mae,reference),s[...,2]],-1)


def calculate(weights,chunk):
    data = []
    for fold in FOLDS:
        dates = np.load(p.DATA/fold/"dates.npy")
        data.append(np.empty((len(dates),len(MODELS),2,7,8,3)))
    for i,m in enumerate(MODELS):
        pooled = 0
        for j,f in enumerate(FOLDS):
            path = p.a.p.BASE/f if m==MODELS[-1] else p.folder(f,m)
            args = [np.load(path/"outer_evaluation"/(key+".npy"),mmap_mode="r")
                    for key in ("predictions","truth","valid")]
            s,daily = accumulate(*args,weights,chunk)
            data[j][:,i] = daily
            pooled = pooled+s
            for scope,stats in [(f,s)]+([("pooled",pooled)] if j==2 else []):
                ref = metrics(stats)[0] if i==0 else nodes(scope,0)[...,0]
                np.save(DATA/f"{scope}_{m}.npy",node_metrics(stats,ref))
    all_days = np.concatenate(data)
    np.save(DATA/"daily.npy",all_days)
    mae,rmse = metrics(all_days)
    np.save(DATA/"daily_metrics.npy",np.stack([mae,rmse,skill(mae,mae[:,[0]])],-1))
    np.save(DATA/"paired.npy",np.stack([v[:,:-1]-v[:,[-1]] for v in (mae,rmse)],-1))
    return data


def nodes(scope,i):
    return np.load(DATA/f"{scope}_{MODELS[i]}.npy",mmap_mode="r")


def regional(data):
    rows,agg = [],[]
    for scope,x in zip(SCOPES,[*data,np.concatenate(data)]):
        mae,rmse = metrics(x.sum(0))
        scores = skill(mae,mae[0])
        for i,m in enumerate(MODELS):
            for w,weight in enumerate(WEIGHTS):
                for j,region in enumerate(REGIONS):
                    key = [scope,weight,region,m]
                    z = scores[i,w,j]
                    full,without = z.mean(),np.delete(z,1).mean()
                    agg.append(key+[full,without,full-without,z[1]/8])
                    for k,target in enumerate(TARGETS):
                        rows.append(key+[target,UNITS[k],mae[i,w,j,k],rmse[i,w,j,k],z[k]])
    keys = ["scope","weight","region","model"]
    df = pd.DataFrame(rows,columns=keys+"target unit mae rmse skill_pct".split())
    old = pd.read_csv(OUT/"temporal_model_metrics.csv")
    cols = ["scope","model","target"]
    sample = df[(df.weight=="equal")&(df.region=="domain")]
    joined = sample.merge(old,on=cols,validate="one_to_one")
    require(len(joined)==192,"Phase 5 coverage")
    for k in ("mae","rmse","skill_pct"):
        np.testing.assert_allclose(joined[k+"_x"],joined[k+"_y"],atol=1e-10,rtol=1e-10)
    df.to_csv(DEST/"regional_model_metrics.csv",index=False)
    a = pd.DataFrame(agg,columns=keys+"all_pct without_pct shift_pp salinity_contribution_pp".split())
    a.iloc[:,:6].to_csv(DEST/"regional_aggregate_skill.csv",index=False)
    a.to_csv(DEST/"regional_salinity_sensitivity.csv",index=False)
    return a

def comparisons(weights):
    summaries,rows,stability = [],[],[]
    for scope in SCOPES:
        candidate = nodes(scope,-1)
        for i,m in enumerate(MODELS):
            v = nodes(scope,i)
            for k,t in enumerate(TARGETS):
                mae,rmse,bias,score,n = v[:,k].T
                summaries.append([scope,m,t,UNITS[k],len(n),int(n.sum()),mae.mean(),
                    *np.percentile(mae,[10,50,90]),np.median(rmse),np.median(bias),
                    np.nanmedian(score),np.isfinite(score).sum()])
            if i==5:
                continue
            delta = v[...,:2]-candidate[...,:2]
            np.save(DATA/f"{scope}_delta_{m}.npy",delta)
            for j,region in enumerate(REGIONS):
                for k,t in enumerate(TARGETS):
                    for h,metric in enumerate(("mae","rmse")):
                        d = delta[:,k,h]
                        keep = np.isfinite(d)&(weights[1,j]>0)
                        z,w = d[keep],weights[0,j,keep]
                        rows.append([scope,region,m,t,metric,len(z),np.sum(z>0),np.sum(z==0),
                            np.sum(z<0),100*np.mean(z>0),100*np.average(z>0,weights=w),
                            100*np.average(z<0,weights=w),np.average(z,weights=w),np.median(z)])
    for i,m in enumerate(MODELS[:-1]):
        deltas = np.stack([nodes(f,i)[...,0]-nodes(f,-1)[...,0] for f in FOLDS])
        for j,region in enumerate(REGIONS):
            use = weights[1,j]>0
            w = weights[0,j,use]
            for k,t in enumerate(TARGETS):
                d = deltas[:,use,k]
                means = np.average(d,axis=1,weights=w)
                stability.append([region,m,t,*means,np.ptp(means),
                    100*np.average((d>0).all(0),weights=w),100*np.average((d<0).all(0),weights=w)])
    a = p.a.table
    a("spatial_model_metrics.csv","scope model target unit nodes observations mean_node_mae p10_mae median_mae p90_mae median_rmse median_bias median_skill_pct defined_skill_nodes".split(),summaries)
    a("spatial_model_comparisons.csv","scope region baseline target metric nodes wins ties losses win_node_pct win_area_pct loss_area_pct area_mean_node_delta median_delta".split(),rows)
    a("spatial_fold_stability.csv","region baseline target F1 F2 F3 range all_win_area_pct all_loss_area_pct".split(),stability)


def run(chunk=7):
    g,weights = verify()
    print("Frozen inventories verified",flush=True)
    DATA.mkdir(exist_ok=True)
    np.save(DATA/"nodes.npy",g["nodes"])
    np.save(DATA/"static.npy",g["static"])
    np.save(DATA/"weights.npy",weights)
    np.save(DATA/"dates.npy",np.concatenate([np.load(p.DATA/f/"dates.npy") for f in FOLDS]))
    data = calculate(weights,chunk)
    regional(data)
    comparisons(weights)
    print("Spatial metrics and Phase 5 checks complete",flush=True)
    from .phase6_maps import draw, MAPS
    draw()
    outputs = [DEST/(k+".csv") for k in ("spatial_model_metrics","regional_model_metrics",
               "regional_aggregate_skill","regional_salinity_sensitivity","spatial_model_comparisons",
               "spatial_fold_stability")]
    outputs.extend(MAPS/f"{i:02}.png" for i in range(1,10))
    arrays = []
    for path in sorted(DATA.glob("*.npy")):
        arr = np.load(path,mmap_mode="r")
        arrays.append(dict(**p.record(path),dtype=str(arr.dtype),shape=arr.shape))
    write(DEST/"spatial_analysis_inventory.json",dict(
        arrays=arrays,outputs=[p.record(path) for path in outputs],
        inputs=[p.record(DEST/name) for name in ["scientific_artifact_inventory.json",
                "extreme_threshold_inventory.json","statistical_analysis_config.json",
                "phase6_experiment_config.json","regional_support.csv"]],
        models=MODELS,scopes=SCOPES,weights=WEIGHTS,regions=REGIONS,targets=TARGETS,units=UNITS,
        node_files="scope_model.npy: node,target,field",node_fields=NODE,
        differences="scope_delta_baseline.npy: node,target,[MAE,RMSE], baseline minus PIGT",
        daily="date,model,weight,region,target,statistic",statistics=FIELDS,
        daily_metrics="date,model,weight,region,target,[MAE,RMSE,MAE skill percent]",
        paired="date,baseline (models except PIGT),weight,region,target,[MAE,RMSE], baseline minus PIGT",
        weights_array="weight,region,node (raw cosine or 1, zero outside)",
        static="node,[depth_m,latitude_N,longitude_E]",nodes="flattened row-major 121x121 grid IDs",
        dates="daily 2024 UTC targets, fold lengths 121/123/122",chunk_days=chunk,
        zero_denominator="NaN",bias="forecast minus truth, circular mean for direction"))


if __name__=="__main__":
    run()
