"""Read-only analysis of completed Tier B exports."""
import json
import numpy as np
import pandas as pd
from . import phase5_queue as q, phase5_pigt_queue as p
from . import phase4_significance as stat
from .phase4_bootstrap import sample_indices, interval
from .phase4_data import TARGETS, UNITS, skill
from .phase5_metrics import errors

OUT = q.OUT
MODELS = (*q.MODELS, p.MODEL)
F = q.FOLDS
END = TARGETS + ["all", "without_salinity"]
BLOCKS = (7, 14)


def hashes():
    old = q.read(OUT/"data_provenance.json")["sha256_working_tree"]
    pub = q.read(OUT.parent/"phase4_reliability/reproducibility_manifest.json")
    prep = q.read(OUT/"preprocessing_manifest.json")
    q.require(prep["targets"] == TARGETS and prep["wind"] == "B", "Preprocessing")
    expected = {q.ROOT/k:v for k,v in old.items()}
    for r in pub["files"] + pub["inputs"]:
        expected[q.ROOT/r["path"]] = r["sha256"]
    for key, base in [("protocol", OUT), ("code", q.ROOT/"src/models")]:
        expected.update({base/k:v for k,v in prep[key].items()})
    expected.update({q.ROOT/prep["cache"]/k:v["sha256"] for k,v in prep["files"].items()})
    expected.update({q.ROOT/"data/raw"/v["file"]:v["sha256"] for v in prep["sources"].values()})
    for path, digest in expected.items():
        q.require(q.sha(path)==digest, "Hash mismatch "+str(path))
    return len(expected)


def runtime(d, fold, model):
    import torch
    r = q.read(d/"runtime.json")
    h = q.read(d/"history.json")
    best = q.read(d/"frozen.json")["selected_epoch"]
    events = [json.loads(x) for x in (d/"progress.log").read_text().splitlines() if x.strip()]
    def stage(s):
        return [e for e in events if e["stage"]==s]
    saved = stage("epoch_saved")
    final = len(saved)
    if final:
        q.require([e["epoch"] for e in saved] == [e["epoch"] for e in h] ==
                  list(range(1, final+1)), "Recovery gap")
        q.require(np.isclose(sum(e["seconds"] for e in h), r["training_epoch_s"])
                  and min(h,key=lambda e:e["inner_loss"])["epoch"]==best, "Epoch audit")
    start = (saved or stage("ridge_saved") or stage("start"))[-1]["elapsed_s"]
    inner = stage("export_inner_validation")[-1]["elapsed_s"]
    w = torch.load(d/"best.pt",map_location="cpu",weights_only=True)["weights"]
    count = sum(x.numel() for x in w.values()) if final else (0 if w is None else w.numel())
    return dict(fold=fold,model=model,device=r["device"],parameters=count,best=best,
                final=final or None,early_stop=final<30 if final else None,
                epoch_s=r["training_epoch_s"] if final else None,
                ridge_fit_window_s=start if model=="ridge" else None,
                final_attempt_s=r["final_attempt_s"],inner_window_s=inner-start,
                outer_window_s=r["final_attempt_s"]-inner,
                allocated_MiB=(max([r["peak_allocated_bytes"] or 0]+
                    [e.get("peak_allocated_bytes",0) or 0 for e in events])/2**20 or None),
                reserved_MiB=(max([r["peak_reserved_bytes"] or 0]+
                    [e.get("peak_reserved_bytes",0) or 0 for e in events])/2**20 or None),
                starts=len(stage("start")),pauses=len(stage("paused")),
                restored_epoch=" ".join(str(e["epoch"]) for e in stage("restored")))


def load():
    cfg = p.plan()
    q.require(cfg["targets"]==TARGETS and cfg["units"]==UNITS,"Target order")
    refs = p.references(cfg)
    bounds = pd.read_csv(OUT/"fold_boundaries.csv").set_index("fold")
    losses, times, manifests = {}, [], {}
    for f in F:
        nodes = np.load(q.ROOT/"data/phase5/B"/f/"graph.npz")["nodes"]
        q.require(len(np.unique(nodes))==cfg["nodes"], "Node IDs")
        days = pd.date_range(bounds.loc[f,"outer_evaluation_start"],bounds.loc[f,"outer_evaluation_end"])
        rows = []
        for m in MODELS:
            d = p.BASE/f if m==p.MODEL else q.folder(f,m)
            if m==p.MODEL:
                p.verify(d,f,refs[f])
            manifests[f+"/"+m] = q.sha(d/"complete.json")
            plan = cfg if m==p.MODEL else q.plan()
            q.require(q.read(d/"config.json")["plan"]==plan, "Plan "+str(d))
            np.testing.assert_array_equal(nodes,np.load(d/"nodes.npy"))
            times.append(runtime(d,f,m))
            def array(k):
                return np.load(d/"outer_evaluation"/(k+".npy"),mmap_mode="r")
            np.testing.assert_array_equal(days.values,array("dates"))
            a,y,v = map(array,["predictions","truth","valid"])
            q.require(a.shape==(len(days),len(nodes),8) and v.all(),"Expected complete outer support")
            daily = np.array([errors(*args) for args in zip(a,y,v)])
            for j,k in enumerate(["daily_mae","daily_mse"]):
                np.testing.assert_array_equal(daily[:,j],array(k))
            rows.append(daily)
        losses[f] = (days,np.stack(rows,axis=1))
        print(f,"verified",flush=True)
    dates = np.concatenate([x.values for x,_ in losses.values()])
    np.testing.assert_array_equal(dates,pd.date_range("2024-01-01","2024-12-31").values)
    return losses,times,manifests

def endpoints(s):
    return np.concatenate([s, s.mean(-1,keepdims=True),
                           np.delete(s,1,axis=-1).mean(-1,keepdims=True)],axis=-1)


def summarize(x):
    mae = x[...,0,:]
    rmse = np.sqrt(x[...,1,:])
    return mae,rmse,endpoints(skill(mae,mae[...,:1,:])),skill(rmse,rmse[...,:1,:])


def draws(x,block,rng,reps):
    ix = sample_indices(len(x),block,rng,reps)
    counts = np.zeros((reps+1,len(x)))
    counts[0] = 1
    np.add.at(counts[1:],(np.arange(reps)[:,None],ix),1)
    return (counts @ x.reshape(len(x),-1)/len(x)).reshape(-1,*x.shape[1:])


def bootstrap(xs,reps=5000):
    rows = []
    for block in BLOCKS:
        rng = np.random.default_rng(42)
        samples = {f:draws(x,block,rng,reps) for f,x in xs.items()}
        samples["pooled"] = np.average(list(samples.values()),axis=0,
                                       weights=[len(x) for x in xs.values()])
        for scope,x in samples.items():
            a,r,s,_ = summarize(x)
            for family,values,labels,units in [
                ("MAE",a,TARGETS,UNITS),("RMSE",r,TARGETS,UNITS),
                ("skill", -s[...,8:],END[8:],["pp"]*2)]:
                delta = values[:,:-1]-values[:,[-1]]
                ci = interval(delta,"effect")
                raw = stat.centered_p(delta)
                holm = stat.adjust(raw.ravel())[0].reshape(raw.shape)
                for i,m in enumerate(q.MODELS):
                    for j,t in enumerate(labels):
                        rows.append(dict(scope=scope,block=block,baseline=m,family=family,
                            target=t,unit=units[j],**{k:v[i,j] for k,v in ci.items()},
                            p=raw[i,j],holm=holm[i,j],significant=holm[i,j]<=.05))
    return pd.DataFrame(rows)


def analyze(losses,times,reps=5000):
    xs = {k:v for k,(_,v) in losses.items()}
    scopes = dict(xs,pooled=np.concatenate(list(xs.values())))
    for omit in F:
        scopes["omit_"+omit] = np.concatenate([xs[f] for f in F if f!=omit])
    estimates = {k:summarize(v.mean(0)) for k,v in scopes.items()}
    estimates["macro"] = tuple(np.mean(a,axis=0) for a in zip(*(estimates[f] for f in F)))
    metrics, aggs, wins, daily, stability = [],[],[],[],[]
    for scope,(a,r,s,rs) in estimates.items():
        for i,m in enumerate(MODELS):
            key = dict(scope=scope,model=m)
            aggs.append(dict(**key,all_pct=s[i,8],without_pct=s[i,9],
                             shift_pp=s[i,8]-s[i,9],salt_contribution_pp=s[i,1]/8,
                             pigt_gap_pp=s[-1,8]-s[i,8],without_gap_pp=s[-1,9]-s[i,9]))
            for j,t in enumerate(TARGETS):
                metrics.append(dict(**key,target=t,unit=UNITS[j],mae=a[i,j],rmse=r[i,j],
                                    skill_pct=s[i,j],rmse_skill_pct=rs[i,j]))
        if scope in (*F,"pooled"):
            x = scopes[scope]
            # Fixed period persistence denominators avoid singular daily ratios.
            scores = endpoints(skill(x[:,:,0],a[0]))
            for i,m in enumerate(MODELS):
                if i:
                    for candidate,base in [(i,0)]+([(5,i)] if i<5 else []):
                        delta = scores[:,candidate]-scores[:,base]
                        delta[:,:8] = x[:,base,0]-x[:,candidate,0]
                        w,tie,z = stat.win_scores(delta)
                        for j,t in enumerate(END):
                            wins.append(dict(scope=scope,model=MODELS[candidate],
                                baseline=MODELS[base],target=t,days=len(x),
                                wins=int(w[:,j].sum()),ties=int(tie[:,j].sum()),
                                rate_pct=100*z[:,j].mean()))
                if scope in F:
                    for date,row in zip(losses[scope][0],x[:,i]):
                        daily.append(dict(fold=scope,date=str(date.date()),model=m,
                            **dict(zip(TARGETS,row[0])),normalized_error_pct=100*(row[0]/a[0]).mean()))
    for i,m in enumerate(MODELS):
        for j,t in enumerate(END):
            vals = [estimates[f][2][i,j] for f in F]
            omit = [estimates["omit_"+f][2][i,j] for f in F]
            stability.append(dict(model=m,target=t,**dict(zip(F,vals)),low=min(vals),high=max(vals),
                range_pp=np.ptp(vals),**dict(zip(["omit_"+f for f in F],omit))))
    ci = bootstrap(xs,reps)
    agg = pd.DataFrame(aggs)
    return dict(model_metrics=pd.DataFrame(metrics),aggregate_skill=agg.iloc[:,:4],
                daily_win_rates=pd.DataFrame(wins),daily_errors=pd.DataFrame(daily),
                bootstrap_intervals=ci.iloc[:,:11],
                significance=ci.drop(columns=["effect_lower","effect_upper","effect_se","effect_excludes_zero"]),
                salinity_sensitivity=agg,fold_stability=pd.DataFrame(stability),
                computational_efficiency=pd.DataFrame(times))


def save(data,folder):
    for name,table in data.items():
        file = name if name.startswith("comput") else "temporal_"+name
        table.to_csv(folder/(file+".csv"),index=False)


def run():
    n = hashes()
    losses,times,manifests = load()
    data = analyze(losses,times)
    save(data,OUT)
    q.write(OUT/"statistical_analysis_config.json",dict(seed=42,repetitions=5000,
        blocks=BLOCKS,confidence=.95,alpha=.05,method="paired noncircular moving blocks within fold",
        families_per_scope_and_block=dict(MAE=40,RMSE=40,skill=10),
        primary="pooled 7-day skill",targets=TARGETS,units=UNITS,wind="B",
        tests="two-sided centered plus one, Holm",ci="percentile",tie=1e-9,
        nodes=12225,days={f:len(x) for f,(_,x) in losses.items()},
        historical_and_preprocessing_hashes=n,manifest_sha256=manifests))
    from .phase5_publication import publish
    publish(data,OUT)


if __name__=="__main__":
    run()
