"""Descriptive evaluation using frozen Phase 6 observations and cutoffs."""
import numpy as np
from . import phase6_spatial as s
from .phase6_spatial import p, DEST, MODELS, FOLDS, REGIONS, WEIGHTS, TARGETS, UNITS
from .phase5_queue import ROOT, require, sha, read, write

DATA = p.DATA/"extremes"
EVENTS = list(p.e.EVENTS)
LEVELS = list(p.e.LEVELS)
BINARY = [0,1,2,3,4,5,6,10]
# First eleven entries are the frozen mappings. Append seven descriptive fields.
CHANNEL = [0,1,1,8,4,5,7,6,6,6,5,0,1,2,3,4,6,7]
LABELS = [*TARGETS,"current_speed"]
UNITS9 = [*UNITS,"m s-1"]
CONDITIONS = ["event","non_event"]
SLICES = dict(F1=slice(0,121),F2=slice(121,244),F3=slice(244,366),pooled=slice(None))


def verify():
    g,w = s.verify()
    inv = read(DEST/"spatial_analysis_inventory.json")
    for key in ("inputs","arrays","outputs"):
        p.a.validate_files(inv[key])
    np.testing.assert_array_equal(w,np.load(s.DATA/"weights.npy"))
    np.testing.assert_array_equal(g["nodes"],np.load(s.DATA/"nodes.npy"))
    dates = np.load(s.DATA/"dates.npy")
    for f in FOLDS:
        np.testing.assert_array_equal(dates[SLICES[f]],np.load(p.DATA/f/"dates.npy"))
    defs = read(DEST/"extreme_event_definitions.json")
    require(defs["events"]==p.e.EVENTS and defs["levels"]==p.e.LEVELS and
            defs["event_order"]==EVENTS and defs["level_order"]==LEVELS,"Definition drift")
    return w


def errors(pred,y):
    a,b = pred.astype(float),y.astype(float)
    delta = a-b
    delta[...,6] = (delta[...,6]+180)%360-180
    current = np.hypot(a[...,2],a[...,3])-np.hypot(b[...,2],b[...,3])
    return np.abs(np.concatenate([delta,current[...,None]],-1)[...,CHANNEL])


def confusion(obs,forecast):
    yes,no = obs==1,obs==0
    require(np.all((forecast!=255)|~(yes|no)),"Missing forecast classification")
    return np.stack([yes&(forecast==1),no&(forecast==1),no&(forecast==0),yes&(forecast==0)],-1)


def scores(cm):
    tp,fp,tn,fn = np.moveaxis(cm,-1,0)
    return np.stack([s.ratio(tp,tp+fp),s.ratio(tp,tp+fn),
                     s.ratio(2*tp,2*tp+fp+fn),s.ratio(tp,tp+fp+fn)],-1)


def aggregate(err,obs,forecast,w):
    """Collapse only the spatial axis. Unknown observations enter neither class."""
    n,k = obs.shape[:2]
    weights = w.reshape(-1,k)
    def reduce(x):
        return (weights@x.reshape(n,k,-1).astype(float,copy=False)).reshape(n,*w.shape[:2],*x.shape[2:])
    event = obs[...,list(range(11))+[10]*7]
    stats = []
    for code in (1,0):
        valid = event==code
        ae = np.where(valid,err,0.)
        stats.append(np.stack([reduce(ae),reduce(ae**2),reduce(valid)],-1))
    cm = reduce(confusion(obs[...,BINARY],forecast[...,BINARY]))
    return np.stack(stats,-2),cm


def generate(w,chunk=4):
    DATA.mkdir(exist_ok=True)
    def output(name,tail):
        return np.lib.format.open_memmap(DATA/(name+".npy"),mode="w+",dtype="f8",
                                        shape=(366,3,6,2,7,*tail))
    sums = output("conditional",(18,2,3))
    cms = output("confusion",(8,4))
    for f in FOLDS:
        cache = p.DATA/f
        cuts = np.load(cache/"thresholds.npy")
        masks = [np.load(cache/(level+".npy"),mmap_mode="r") for level in LEVELS]
        source = p.folder(f,"persistence")/"outer_evaluation"
        truth,valid = [np.load(source/(k+".npy"),mmap_mode="r") for k in ("truth","valid")]
        require(valid.all(),"Complete outer labels required by this release")
        for m,model in enumerate(MODELS):
            path = p.a.p.BASE/f if model==MODELS[-1] else p.folder(f,model)
            pred = np.load(path/"outer_evaluation/predictions.npy",mmap_mode="r")
            for start in range(0,len(pred),chunk):
                end = min(len(pred),start+chunk)
                ix = slice(start,end)
                offset = SLICES[f].start
                day = slice(offset+start,offset+end)
                err = errors(pred[ix],truth[ix])
                for l,cut in enumerate(cuts):
                    obs = masks[l][ix]
                    if m==0:
                        np.testing.assert_array_equal(obs,p.e.classify(truth[ix],valid[ix],cut))
                    detected = p.e.classify(pred[ix],valid[ix],cut)
                    sums[day,l,m],cms[day,l,m] = aggregate(err,obs,detected,w)
        sums.flush()
        cms.flush()
        print(f,"daily statistics saved",flush=True)
    return sums,cms


def paired(sums,cms):
    shape = (366,3,5,2,7)
    errors_out = np.lib.format.open_memmap(DATA/"paired_errors.npy",mode="w+",dtype="f8",
                                         shape=(*shape,11,2,2))
    csi_out = np.lib.format.open_memmap(DATA/"paired_csi.npy",mode="w+",dtype="f8",
                                      shape=(*shape,8))
    for i in range(0,366,14):
        ix = slice(i,i+14)
        ma,rm = s.metrics(sums[ix,...,:11,:,:])
        for j,v in enumerate((ma,rm)):
            errors_out[ix,...,j] = v[:,:,:5]-v[:,:,5:6]
        csi = scores(cms[ix])[...,3]
        csi_out[ix] = csi[:,:,5:6]-csi[:,:,:5]
    errors_out.flush()
    csi_out.flush()


def daily(chunk=4):
    w = verify()
    print("Verified frozen inputs",flush=True)
    x,c = generate(w,chunk)
    paired(x,c)


def gate(n,dates,nodes,bins,folds,pooled):
    cfg = p.STATS
    return (n>=cfg["min_node_days"] and dates>=cfg["min_dates"] and
            nodes>=cfg["min_nodes"] and bins>=cfg["min_occupied_7day_bins"] and
            (not pooled or folds>=cfg["min_folds_pooled"]))


def support(sums,w):
    import pandas as pd
    frozen = pd.read_csv(DEST/"event_support_summary.csv").set_index(["fold","level","region","event"])
    rows = []
    for l,level in enumerate(LEVELS):
        touched = {}
        for f in FOLDS:
            mask = np.load(p.DATA/f/(level+".npy"),mmap_mode="r")
            touched[f] = np.stack([(mask==code).any(0) for code in (1,0)],-1)
        for scope,ix in SLICES.items():
            folds = FOLDS if scope=="pooled" else [scope]
            nodes = np.logical_or.reduce([touched[f] for f in folds])
            daily_counts = sums[:,l,0,1,:,:11,:,2]
            for j,region in enumerate(REGIONS):
                affected = nodes[w[1,j]>0].sum(0)
                for h,event in enumerate(EVENTS):
                    for b,condition in enumerate(CONDITIONS):
                        counts = daily_counts[:,j,h,b]
                        n = int(counts[ix].sum())
                        dates = int((counts[ix]>0).sum())
                        bins = sum(len(np.unique(np.flatnonzero(counts[SLICES[f]])//7)) for f in folds)
                        represented = sum(int(counts[SLICES[f]].any()) for f in folds)
                        size = int(affected[h,b])
                        if scope!="pooled" and b==0:
                            old = frozen.loc[(scope,level,region,event)]
                            require((n,dates,bins,size)==tuple(old[k] for k in
                                    ("event_node_days","dates","occupied_week_bins","affected_nodes")),
                                    "Support drift")
                        ok = gate(n,dates,size,bins,represented,scope=="pooled")
                        rows.append([scope,level,region,event,condition,n,dates,size,bins,represented,ok])
    return pd.DataFrame(rows,columns="scope level region event condition node_days dates nodes bins folds support_gate".split())


def tables(sums,cms,w):
    import pandas as pd
    labels = [LABELS[i] for i in CHANNEL]
    units = [UNITS9[i] for i in CHANNEL]
    frames,det = [],[]
    base = ["level","model","weight","region"]
    keys = ["scope",*base,"event","target","unit"]
    cmkeys = ["scope",*base,"event"]
    product = [LEVELS,MODELS,WEIGHTS,REGIONS]
    for scope,ix in SLICES.items():
        total = sums[ix].sum(0)
        cm = cms[ix].sum(0)
        mae,rmse = s.metrics(total)
        np.testing.assert_allclose(cm[...,0]+cm[...,3],total[...,BINARY,0,2],atol=1e-7)
        np.testing.assert_allclose(cm[...,1]+cm[...,2],total[...,BINARY,1,2],atol=1e-7)
        scores_mae = s.skill(mae,mae[:,0:1])
        frame = pd.MultiIndex.from_product([*product,range(18),CONDITIONS],
                            names=base+["channel","condition"]).to_frame(index=False)
        frame["scope"] = scope
        frame["event"] = frame.channel.map(lambda i: EVENTS[min(i,10)])
        frame["target"] = frame.channel.map(lambda i: labels[i])
        frame["unit"] = frame.channel.map(lambda i: units[i])
        for key,values in zip(["valid_weight","mae","rmse","skill_pct"],
                              [total[...,2],mae,rmse,scores_mae]):
            frame[key] = values.ravel()
        frames.append(frame)
        detection = pd.MultiIndex.from_product([*product,[EVENTS[i] for i in BINARY]],
                        names=base+["event"]).to_frame(index=False)
        detection["scope"] = scope
        for names,arr in [(["tp","fp","tn","fn"],cm),(["precision","recall","f1","csi"],scores(cm))]:
            detection[names] = arr.reshape(-1,4)
        detection[["raw_tp","raw_fp","raw_tn","raw_fn"]] = np.broadcast_to(
            cm[:,:,1:2],cm.shape).reshape(-1,4).astype(int)
        det.append(detection)
    sup = support(sums,w)
    shared = ["scope","level","region","event"]
    all_rows = pd.concat(frames).merge(sup,on=shared+["condition"],validate="many_to_one")
    def save(name,df):
        df.to_csv(DEST/(name+".csv"),index=False,na_rep="NA")
    compound = all_rows[all_rows.event=="compound"].copy()
    compound["role"] = np.where(compound.channel==10,"frozen wind endpoint","descriptive")
    save("compound_event_metrics",compound.drop(columns="channel"))
    main = all_rows[all_rows.channel<11].drop(columns="channel")
    save("extreme_event_model_metrics",main)
    positives = main[main.condition=="event"]
    controls = main[main.condition=="non_event"]
    both = positives.merge(controls,on=keys,suffixes=("_event","_control"),validate="one_to_one")
    for name in ("mae","rmse"):
        both[name+"_increase"] = both[name+"_event"]-both[name+"_control"]
    both["both_supported"] = both.support_gate_event & both.support_gate_control
    save("event_non_event_comparisons",both)
    detects = pd.concat(det).merge(both[cmkeys+["both_supported","node_days_event","dates_event"]],
                                  on=cmkeys,validate="one_to_one")
    save("extreme_event_detection_metrics",detects)
    regional = both.merge(detects[cmkeys+["f1","csi"]],on=cmkeys,how="left")
    selected = cmkeys+["target","unit","mae_event","mae_control","rmse_event","mae_increase",
                      "skill_pct_event","node_days_event","dates_event","both_supported","f1","csi"]
    save("extreme_regional_performance",regional[(regional.level=="primary")&
                                          (regional.weight=="cosine")][selected])
    save("extreme_threshold_sensitivity",regional[regional.scope=="pooled"][selected])
    pairkeys = [k for k in keys if k!="model"]+["condition"]
    main = main.merge(detects[cmkeys+["csi"]],on=cmkeys,how="left")
    compare = main[main.model!=MODELS[-1]].merge(main[main.model==MODELS[-1]],on=pairkeys,
                                     suffixes=("_baseline","_pigt"),validate="many_to_one")
    for k in ("mae","rmse"):
        compare[k+"_advantage"] = compare[k+"_baseline"]-compare[k+"_pigt"]
    compare["csi_advantage"] = (compare.csi_pigt-compare.csi_baseline).where(compare.condition=="event")
    save("extreme_event_model_comparisons",compare[pairkeys+["model_baseline","mae_advantage",
         "rmse_advantage","csi_advantage","node_days_pigt","dates_pigt","support_gate_pigt"]])
    return regional


TABLES = ["extreme_event_model_metrics","extreme_event_detection_metrics",
          "extreme_event_model_comparisons","event_non_event_comparisons",
          "compound_event_metrics","extreme_threshold_sensitivity","extreme_regional_performance"]


def figures(regional):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    folder = DEST/"preliminary_extremes"
    folder.mkdir(exist_ok=True)
    selected = regional[(regional.scope=="pooled")&(regional.region=="domain")&
                        (regional.weight=="cosine")&(regional.level=="primary")]
    names = ["Persistence","Ridge","GRU","DLinear","STGCN","PIGT v3"]
    output = []
    for key,events,title in [
        ("skill_pct_event",EVENTS,"Event MAE skill vs Persistence (%)"),
        ("csi",[EVENTS[i] for i in BINARY],"Critical success index")]:
        x = selected.pivot(index="event",columns="model",values=key).loc[events,list(MODELS)]
        fig,ax = plt.subplots(figsize=(9,6.5),layout="constrained")
        scale = max(abs(x.values.min()),abs(x.values.max()))
        ax.imshow(x,cmap="RdBu" if key!="csi" else "Blues",aspect="auto",
                  vmin=-scale if key!="csi" else 0,vmax=scale)
        for (i,j),value in np.ndenumerate(x.values):
            ax.text(j,i,format(value,".3f" if key=="csi" else ".1f"),ha="center",va="center",
                    color="white" if abs(value)>.6*scale else "#15283a")
        ax.set_xticks(range(6),names)
        ax.set_yticks(range(len(events)),[e.replace("_"," ").capitalize() for e in events])
        ax.set_title(title+"\n2024 • Descriptive, cosine weighted • primary tails",pad=14)
        ax.set_xlabel("Compound error uses wind speed. Calm direction has only five active dates."
                      if key!="csi" else "Higher is better. Each row uses its own frozen event definition.")
        file = folder/(key+".png")
        fig.savefig(file,dpi=160)
        plt.close(fig)
        output.append(file)
    return output


def export():
    w = np.load(s.DATA/"weights.npy")
    x,c = [np.load(DATA/(k+".npy"),mmap_mode="r") for k in ("conditional","confusion")]
    regional = tables(x,c,w)
    files = figures(regional)+[DEST/(k+".csv") for k in TABLES]
    arrays = []
    for name in ("conditional","confusion","paired_errors","paired_csi"):
        path = DATA/(name+".npy")
        arr = np.load(path,mmap_mode="r")
        arrays.append(dict(**p.record(path),shape=arr.shape,dtype=str(arr.dtype)))
    write(DEST/"extreme_analysis_inventory.json",dict(
        arrays=arrays,outputs=[p.record(f) for f in files],
        inputs=[p.record(DEST/name) for name in ("scientific_artifact_inventory.json",
        "extreme_threshold_inventory.json","spatial_analysis_inventory.json",
        "extreme_event_definitions.json","statistical_analysis_config.json",
        "SPATIAL_EXTREME_PROTOCOL.md","event_support_summary.csv")],
        prefix_axes=["date","level","model","weight","region"],levels=LEVELS,
        models=MODELS,weights=WEIGHTS,regions=REGIONS,dates=p.record(s.DATA/"dates.npy"),
        fold_offsets=[0,121,244,366],conditions=CONDITIONS,
        channels=[dict(event=EVENTS[min(i,10)],target=LABELS[j],unit=UNITS9[j])
                  for i,j in enumerate(CHANNEL)],
        binary_events=[EVENTS[i] for i in BINARY],
        conditional="prefix + channel, condition, [absolute_sum,squared_sum,valid_weight]",
        confusion="prefix + binary_event, [TP,FP,TN,FN]",
        paired_errors="prefix + first 11 channels, condition, [MAE,RMSE], baseline minus PIGT",
        paired_csi="prefix + binary_event, PIGT minus baseline",
        paired_model_axis=MODELS[:-1],undefined="NaN or CSV NA",seed=42,
        note="Daily paired metrics are descriptive. Resample full daily sums for inference."))


if __name__=="__main__":
    daily()
    export()
