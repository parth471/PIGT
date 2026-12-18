"""Frozen Phase 6 paired inference from daily sufficient statistics only."""
from itertools import product
from time import perf_counter
import numpy as np
import pandas as pd
import psutil
from threadpoolctl import threadpool_limits
from . import phase6_extremes as e
from .phase6_extremes import s,p,DEST,MODELS,REGIONS,FOLDS,EVENTS,CONDITIONS
from .phase5_queue import ROOT,OUT,read,sha,write,require
from .phase4_bootstrap import sample_indices
from .phase4_significance import adjust,centered_p

CFG = p.STATS
FAMILIES = CFG["families"]
DETECT = [EVENTS[i] for i in e.BINARY]
KEY = ["family","region","endpoint","condition","baseline"]
DATA = p.DATA/"reliability"
SETTINGS = {
    "primary":(7,0,0), "block14":(14,0,0), "equal":(7,1,0),
    "broad":(7,0,1), "strict":(7,0,2)}
NAMES = ["regional_bootstrap_intervals","regional_significance","aggregate_skill_significance",
         "extreme_bootstrap_intervals","extreme_significance","detection_significance",
         "statistical_support_summary","statistical_sensitivity"]


def verify():
    # Hash streams only. The forecast tensors never enter the bootstrap process.
    a = p.a
    old = read(DEST/"scientific_artifact_inventory.json")
    require(old["verified"]==a.inventories(),"Historical inputs")
    plan = a.p.plan()
    refs = a.p.references(plan)
    graphs,geo = a.geography()
    require(geo==old["spatial"] and old["phase5_commit"]==a.BASE,"Spatial audit")
    expected = set(product(FOLDS,MODELS))
    for run in old["experiments"]:
        f,m = run["fold"],run["model"]
        expected.remove((f,m))
        path = ROOT/run["path"]
        if m==MODELS[-1]:
            a.p.verify(path,f,refs[f])
        require(sha(path/"complete.json")==run["completion_sha256"] and
                {k:v["sha256"] for k,v in run["files"].items()}==read(path/"complete.json")["files"]
                and len(run["files"])==20,"Completion inventory")
    require(not expected,"Missing experiment")
    cfg = read(DEST/"phase6_experiment_config.json")
    require(cfg["audit_sha256"]==sha(DEST/"scientific_artifact_inventory.json") and
            cfg["region_rules"]==p.r.RULES and read(DEST/"statistical_analysis_config.json")==CFG,
            "Preregistration mismatch")
    defs = read(DEST/"extreme_event_definitions.json")
    require(defs["events"]==p.e.EVENTS and defs["levels"]==p.e.LEVELS and
            defs["event_order"]==EVENTS and defs["level_order"]==e.LEVELS,"Event definitions")
    inv = read(DEST/"extreme_threshold_inventory.json")
    dates = np.load(s.DATA/"dates.npy")
    a.calendar([dates])
    for f in FOLDS:
        for name in ["thresholds","counts","nodes","dates","train_dates",*e.LEVELS]:
            require(p.record(p.DATA/f/(name+".npy"))==inv[f][name],"Frozen threshold/mask")
        np.testing.assert_array_equal(np.load(p.DATA/f/"dates.npy"),dates[e.SLICES[f]])
        np.testing.assert_array_equal(graphs[f]["nodes"],np.load(p.DATA/f/"nodes.npy"))
    for name in ["spatial_analysis","extreme_analysis"]:
        info = read(DEST/(name+"_inventory.json"))
        for key in ("inputs","arrays","outputs"):
            a.validate_files(info[key])
        require(info["regions"]==REGIONS and info["models"]==list(MODELS)
                and info["weights"]==s.WEIGHTS,"Daily axes")
    require(info["fold_offsets"]==[0,121,244,366] and info["binary_events"]==DETECT
            and info["conditions"]==CONDITIONS and info["levels"]==e.LEVELS,"Event axes")
    static = graphs["F1"]["static"]
    area,masks = p.r.regions(static)
    keep = np.array(list(masks.values()))
    weights = np.load(s.DATA/"weights.npy")
    np.testing.assert_array_equal(weights,np.stack([keep*np.cos(np.deg2rad(static[:,1])),keep]))
    require(pd.read_csv(DEST/"spatial_regions.csv").set_index("region").rule.to_dict()==p.r.RULES,
            "Regional definitions")
    return weights


def counts(block,reps=5000,lengths=(121,123,122)):
    rng = np.random.default_rng(42)
    parts = []
    for n in lengths:
        ix = sample_indices(n,block,rng,reps)
        part = np.zeros((reps,n),dtype=np.uint8)
        np.add.at(part,(np.arange(reps)[:,None],ix),1)
        require((part.sum(1)==n).all(),"Draw crossed boundary")
        parts.append(part)
    return np.concatenate(parts,axis=1)


def reconstruct(x,kind):
    if kind=="detection":
        tp,fp,tn,fn = np.moveaxis(x,-1,0)
        return {"detection_CSI":np.where(tp+fn>0,s.ratio(tp,tp+fn+fp),np.nan)}
    mae,rmse = s.metrics(x)
    result = {kind+"_MAE":mae,kind+"_RMSE":rmse}
    if kind=="regional":
        skill = s.skill(mae,mae[:,0:1])
        result["aggregate_skill"] = np.stack([skill.mean(-1),
            np.delete(skill,1,axis=-1).mean(-1)],axis=-1)
    return result


def infer(values,gate):
    point = values[0]
    valid = values[1:][np.isfinite(values[1:])]
    n = len(valid)
    fraction = n/(len(values)-1)
    reason = ("support" if not gate else "undefined" if not np.isfinite(point) else
              "draws" if fraction<CFG["min_valid_fraction"] else "ok")
    if reason!="ok":
        return n,fraction,reason,np.nan,np.nan,np.nan,1.0,"withheld"
    lo,hi = np.percentile(valid,[2.5,97.5])
    raw = float(centered_p(np.r_[point,valid]))
    return n,fraction,reason,lo,hi,raw,raw,("positive" if lo>0 else "negative" if hi<0 else "includes_zero")


def labels(family):
    if family=="aggregate_skill":
        return [("all","all","pp"),("without_salinity","all","pp")]
    if family.startswith("regional"):
        return [(t,"all",u) for t,u in zip(s.TARGETS,s.UNITS)]
    if family=="detection_CSI":
        return [(event,"detection","CSI") for event in DETECT]
    return [(event,c,e.UNITS9[e.CHANNEL[i]]) for i,event in enumerate(EVENTS) for c in CONDITIONS]


def expected_keys(families):
    return {(fam,r,t,c,b) for fam in families for r in REGIONS
            for t,c,_ in labels(fam) for b in MODELS[:-1]}


def correct(df,families):
    keys = expected_keys(families)
    require(len(df)==len(keys) and set(df[KEY].itertuples(index=False,name=None))==keys,
            "Family membership mismatch")
    for family in families:
        selected = df.family==family
        require(selected.sum()==FAMILIES[family],"Family size mismatch")
        df.loc[selected,"holm_p"] = adjust(df.loc[selected,"family_p"])[0]
    df["decision"] = np.select([df.reason!="ok",df.holm_p>.05,df.effect>0],
                          ["withheld","unresolved","PIGT"],default="baseline")
    return df


def inputs():
    def load(path):
        return np.load(path,mmap_mode="r")
    return (load(s.DATA/"daily.npy"),load(e.DATA/"conditional.npy"),load(e.DATA/"confusion.npy"))


def jobs(arrays,ix,weight,level,region,events_only=False):
    reg,cond,detect = arrays
    if not events_only:
        yield "regional",reg[ix,:,weight,region]
    yield "conditional",cond[ix,level,:,weight,region,:11].reshape(-1,6,22,3)
    yield "detection",detect[ix,level,:,weight,region]


def simulate(x,draws,kind):
    # One region and one outcome group per matrix multiply. Row zero is unresampled.
    flat = np.ascontiguousarray(x.reshape(len(x),-1))
    total = np.vstack([flat.sum(0),draws@flat])
    return reconstruct(total.reshape(-1,*x.shape[1:]),kind)


def support(arrays,weights):
    sup = e.support(arrays[1],weights)
    return sup.set_index(["scope","level","region","event","condition"]).support_gate.to_dict()


def evaluate(arrays,gates,draws,setting,scope="pooled",regions=REGIONS):
    block,w,l = SETTINGS[setting]
    ix = e.SLICES[scope]
    matrix = np.ascontiguousarray(draws[:,ix],dtype=float)
    rows = []
    for j,region in enumerate(REGIONS):
        if region not in regions:
            continue
        for kind,x in jobs(arrays,ix,w,l,j,l!=0):
            for family,est in simulate(x,matrix,kind).items():
                for k,(target,condition,unit) in enumerate(labels(family)):
                    if kind=="regional":
                        gate = True
                    else:
                        required = CONDITIONS if kind=="detection" else [condition]
                        gate = all(gates[scope,e.LEVELS[l],region,target,c] for c in required)
                    for i,model in enumerate(MODELS[:-1]):
                        delta = est[:,i,k]-est[:,5,k]
                        if kind=="detection" or family=="aggregate_skill":
                            delta = -delta
                        rows.append([family,region,target,condition,model,scope,setting,block,
                                     s.WEIGHTS[w],e.LEVELS[l] if kind!="regional" else "none",unit,
                                     est[0,5,k],est[0,i,k],delta[0],gate,*infer(delta,gate)])
    cols = KEY+"scope setting block weight level unit pigt reference effect support_gate valid_draws valid_fraction reason lower upper raw_p family_p ci_class".split()
    return pd.DataFrame(rows,columns=cols)


def point_checks(arrays):
    """Match every relevant Phase 3/4 spatial and event table row, including NA."""
    n = 0
    def check(file,axes,columns):
        nonlocal n
        table = pd.read_csv(DEST/(file+".csv"))
        index = pd.MultiIndex.from_product(axes.values(),names=axes.keys())
        actual = table.set_index(list(axes)).loc[index]
        require(len(actual)==len(index)==len(table),file)
        for col,data in columns.items():
            np.testing.assert_allclose(actual[col].values,data.ravel(),equal_nan=True,
                                       atol=1e-10,rtol=1e-10,err_msg=file+" "+col)
        n += len(actual)
    reg,cond,det = arrays
    def pool(a):
        return np.stack([a[ix].sum(0) for ix in e.SLICES.values()])
    axes = dict(scope=e.SLICES.keys(),model=MODELS,weight=s.WEIGHTS,region=REGIONS)
    x = pool(reg)
    a,b = s.metrics(x)
    z = s.skill(a,a[:,0:1])
    check("regional_model_metrics",dict(**axes,target=s.TARGETS),dict(mae=a,rmse=b,skill_pct=z))
    check("regional_aggregate_skill",axes,dict(all_pct=z.mean(-1),without_pct=np.delete(z,1,-1).mean(-1)))
    axes = dict(scope=e.SLICES.keys(),level=e.LEVELS,model=MODELS,weight=s.WEIGHTS,region=REGIONS)
    x = pool(cond[...,:11,:,:])
    a,b = s.metrics(x)
    check("extreme_event_model_metrics",dict(**axes,event=EVENTS,condition=CONDITIONS),
          dict(mae=a,rmse=b,skill_pct=s.skill(a,a[:,:,0:1]),valid_weight=x[...,2]))
    x = pool(det)
    check("extreme_event_detection_metrics",dict(**axes,event=DETECT),
          dict(csi=e.scores(x)[...,3],tp=x[...,0],fp=x[...,1],tn=x[...,2],fn=x[...,3]))
    return n


def sensitivity(primary,other):
    keys = primary[KEY+["effect","ci_class","decision","holm_p"]]
    merge = other.merge(keys,on=KEY,suffixes=("","_primary"),validate="many_to_one")
    require(len(merge)==len(other),"Missing primary counterpart")
    left,right = merge.effect,merge.effect_primary
    merge["direction_changed"] = (np.sign(left)!=np.sign(right)).where(left.notna()&right.notna())
    merge["ci_changed"] = merge.ci_class!=merge.ci_class_primary
    merge["decision_changed"] = merge.decision!=merge.decision_primary
    return merge


def analyze(arrays,gates,matrices):
    settings = []
    for setting,(block,_,level) in SETTINGS.items():
        df = evaluate(arrays,gates,matrices[block],setting)
        families = [f for f in FAMILIES if not level or f.startswith(("conditional","detection"))]
        settings.append(correct(df,families))
    primary = settings[0]
    require(len(primary)==2450,"Wrong primary count")
    folds = []
    for f in FOLDS:
        df = evaluate(arrays,gates,matrices[7],"primary",scope=f)
        require(set(df[KEY].itertuples(index=False,name=None))==expected_keys(FAMILIES),"Fold labels")
        df["setting"] = "fold_descriptive"
        df["decision"] = np.where(df.reason=="ok","descriptive","withheld")
        df[["raw_p","family_p","holm_p"]] = np.nan
        folds.append(df)
    all_rows = pd.concat([primary,*folds],ignore_index=True)
    alt = sensitivity(primary,pd.concat(settings[1:],ignore_index=True))
    summary = pd.concat([all_rows,alt]).groupby(["scope","setting","family","reason","decision"],
              as_index=False).agg(hypotheses=("effect","size"),min_valid=("valid_draws","min"),
                                  max_valid=("valid_draws","max"))
    tables = {}
    for name,prefix in [("regional","regional"),("extreme","conditional")]:
        sub = all_rows[all_rows.family.str.startswith(prefix)]
        tables[name+"_bootstrap_intervals"] = sub.drop(columns=["raw_p","family_p","holm_p","decision"])
        tables[name+"_significance"] = primary[primary.family.str.startswith(prefix)]
    tables["aggregate_skill_significance"] = all_rows[all_rows.family=="aggregate_skill"]
    tables["detection_significance"] = all_rows[all_rows.family=="detection_CSI"]
    tables["statistical_support_summary"] = summary
    tables["statistical_sensitivity"] = alt
    return tables


def save(tables):
    for name in NAMES:
        tables[name].to_csv(DEST/(name+".csv"),index=False,na_rep="NA")


@threadpool_limits.wrap(limits=1)
def run():
    start = perf_counter()
    weights = verify()
    arrays = inputs()
    gates = support(arrays,weights)
    n = point_checks(arrays)
    print("Verified rows",n,flush=True)
    DATA.mkdir(exist_ok=True)
    matrices = {}
    for block in CFG["blocks_days"]:
        matrix = counts(block)
        np.save(DATA/f"counts_{block}.npy",matrix)
        matrices[block] = matrix
    clock = perf_counter()
    evaluate(arrays,gates,matrices[7],"primary",regions=["domain"])
    bench = perf_counter()-clock
    proc = psutil.Process()
    memory = proc.memory_info().peak_wset
    print("350 comparisons",bench,"s. Peak bytes",memory,flush=True)
    clock = perf_counter()
    tables = analyze(arrays,gates,matrices)
    save(tables)
    finished = perf_counter()
    print("analysis_s",finished-clock,"total_s",finished-start,"peak_bytes",proc.memory_info().peak_wset,flush=True)
    write(DEST/"statistical_analysis_inventory.json",dict(
        configuration=CFG,settings=SETTINGS,setting_axes=["days","weight_index","level_index"],
        levels=e.LEVELS,weights=s.WEIGHTS,verified_point_rows=n,
        primary_hypotheses=2450,fold_offsets=[0,121,244,366],blas_threads=1,
        count_axes=["replicate","date"],count_dtype="uint8",dates=p.record(s.DATA/"dates.npy"),
        counts=[p.record(DATA/f"counts_{b}.npy") for b in matrices],
        inputs=[p.record(DEST/file) for file in ["statistical_analysis_config.json",
            "SPATIAL_EXTREME_PROTOCOL.md","spatial_analysis_inventory.json","extreme_analysis_inventory.json",
            "scientific_artifact_inventory.json","extreme_threshold_inventory.json","phase6_experiment_config.json"]]
            +[p.record(d/file) for d,file in [(s.DATA,"daily.npy"),(e.DATA,"conditional.npy"),
                                              (e.DATA,"confusion.npy")]],
        outputs=[dict(**p.record(DEST/(file+".csv")),rows=len(tables[file])) for file in NAMES]))


if __name__=="__main__":
    run()
