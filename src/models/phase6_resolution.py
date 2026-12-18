"""Post hoc 50,000-replicate resolution check. Never overwrite Milestone 5."""
from time import perf_counter
from hashlib import sha256
import numpy as np
import pandas as pd
import psutil
from threadpoolctl import threadpool_limits
from . import phase6_reliability as r
from .phase5_queue import read, write, require, sha, ROOT

DEST = r.DEST/"bootstrap_resolution_sensitivity"
TAG = "post hoc bootstrap resolution sensitivity"
REPS = 50000
BATCH = 1000
KEY = ["setting",*r.KEY]
FROZEN = {
    r.DEST/"statistical_analysis_inventory.json":"bbcfdb1540f7fa51eb66b3b6de42779ee15d8eefa0d12dec7c03e206d9fb913a",
    r.DEST/"MILESTONE_5_SUMMARY.md":"b6f919f3f320095cc53de1450773985532ca7989e94bec35e2bb00aa8c035ddf",
    r.DEST/"STATISTICAL_RELIABILITY_REPORT.md":"1250121b98bdbd7925769ab414e8e9089f2b29b32c73c5ab6dff4d26e5fbdd41",
    ROOT/"src/models/phase6_reliability.py":"0f8de87cdb640d6f18028ca06ffc14b79abca84bb683eb9ccba1904b3373f1f6",
    ROOT/"tests/test_phase6_reliability.py":"be99d72b9412cf66e89cce1f1966c980fe67fff784282ab4c357ccb8486c2dbc"}
TABLES = ["high_resolution_significance","resolution_comparison","hypothesis_family_summary"]


def verify_original():
    for file,digest in FROZEN.items():
        require(sha(file)==digest,"Original Milestone 5 file changed: "+str(file))
    inv = read(r.DEST/"statistical_analysis_inventory.json")
    require(inv["configuration"]==r.CFG and inv["settings"]==
            {k:list(v) for k,v in r.SETTINGS.items()},"Frozen protocol mismatch")
    for key in ("inputs","counts","outputs"):
        r.p.a.validate_files(inv[key])
    r.p.a.validate_files([inv["dates"]])


def batches(n,size):
    for start in range(0,n,size):
        yield slice(start,min(start+size,n))


def multiplicities(block,n=REPS,size=BATCH):
    """Keep the original fold-major RNG stream, even at a batch boundary."""
    rng = np.random.default_rng(42)
    matrix = np.zeros((n,366),dtype=np.uint8)
    for f in r.FOLDS:
        fold = matrix[:,r.e.SLICES[f]]
        days = fold.shape[1]
        width = (days+block-1)//block
        for ix in batches(n,size):
            m = ix.stop-ix.start
            starts = rng.integers(0,days-block+1,(m,width))
            indices = (starts[...,None]+np.arange(block)).reshape(m,-1)[:,:days]
            np.add.at(fold[ix],(np.arange(m)[:,None],indices),1)
        require((fold.sum(1)==days).all(),"Wrong fold length")
    return matrix


def contrasts(x,draws,kind,size=BATCH):
    """Retain paired effects for a single region and outcome group for exact quantiles."""
    flat = np.ascontiguousarray(x.reshape(len(x),-1))
    point = r.reconstruct(flat.sum(0).reshape(1,*x.shape[1:]),kind)
    effects = {family:np.empty((5,v.shape[2],len(draws)+1)) for family,v in point.items()}
    for ix in batches(len(draws),size):
        sums = draws[ix].astype(float)@flat
        for family,v in r.reconstruct(sums.reshape(-1,*x.shape[1:]),kind).items():
            sign = -1 if family in ("aggregate_skill","detection_CSI") else 1
            effect = effects[family]
            effect[:,:,ix.start+1:ix.stop+1] = sign*(v[:,:5]-v[:,5:6]).transpose(1,2,0)
            if ix.start==0:
                obs = point[family][0]
                effect[:,:,0] = sign*(obs[:5]-obs[5])
    return point,effects


def region_rows(arrays,gates,draws,setting,j):
    block,w,l = r.SETTINGS[setting]
    region = r.REGIONS[j]
    rows = []
    for kind,x in r.jobs(arrays,slice(None),w,l,j,l!=0):
        point,effects = contrasts(x,draws,kind)
        for family,est in point.items():
            for k,(target,condition,unit) in enumerate(r.labels(family)):
                required = r.CONDITIONS if kind=="detection" else [condition]
                gate = kind=="regional" or all(gates["pooled",r.e.LEVELS[l],region,target,c]
                                               for c in required)
                for i,model in enumerate(r.MODELS[:-1]):
                    v = effects[family][i,k]
                    rows.append([family,region,target,condition,model,"pooled",setting,block,
                                 r.s.WEIGHTS[w],r.e.LEVELS[l] if kind!="regional" else "none",
                                 unit,est[0,5,k],est[0,i,k],v[0],gate,*r.infer(v,gate)])
        del effects
    return rows


def evaluate(arrays,gates,draws,setting):
    values = [row for j in range(7) for row in region_rows(arrays,gates,draws,setting,j)]
    cols = r.KEY+"scope setting block weight level unit pigt reference effect support_gate valid_draws valid_fraction reason lower upper raw_p family_p ci_class".split()
    df = pd.DataFrame(values,columns=cols)
    families = [f for f in r.FAMILIES if not r.SETTINGS[setting][2] or
                f.startswith(("conditional","detection"))]
    return r.correct(df,families)


def original():
    df = pd.concat([pd.read_csv(r.DEST/(name+".csv"),float_precision="round_trip")
                    for name in r.NAMES if name.endswith("significance")])
    alt = pd.read_csv(r.DEST/"statistical_sensitivity.csv",float_precision="round_trip")
    return pd.concat([df[df.setting=="primary"],alt[df.columns]],ignore_index=True)


def compare(df,old):
    paired = df.merge(old,on=KEY,suffixes=("_50000","_5000"),validate="one_to_one")
    require(len(paired)==len(df)==len(old)==10990,"Missing comparisons")
    for k in ["support_gate","weight","level","unit","block","scope"]:
        require((paired[k+"_50000"]==paired[k+"_5000"]).all(),k+" mismatch")
    for k in ("effect","pigt","reference"):
        np.testing.assert_allclose(paired[k+"_50000"],paired[k+"_5000"],atol=1e-10,rtol=1e-10)
    for k in ("lower","upper"):
        paired[k+"_shift"] = paired[k+"_50000"]-paired[k+"_5000"]
    paired["ci_changed"] = paired.ci_class_50000!=paired.ci_class_5000
    paired["decision_changed"] = paired.decision_50000!=paired.decision_5000
    for model in ("PIGT","baseline"):
        paired["new_"+model] = (paired.decision_50000==model)&(paired.decision_5000=="unresolved")
        for n in (5000,50000):
            paired[f"{model}_{n}"] = paired[f"decision_{n}"]==model
    paired["withheld"] = paired.decision_50000=="withheld"
    paired["lost"] = paired.decision_5000.isin(["baseline","PIGT"])&~paired.decision_50000.isin(["baseline","PIGT"])
    summary = paired.groupby(["setting","family"],as_index=False).agg(
        hypotheses=("region","size"),withheld=("withheld","sum"),
        original_positive=("PIGT_5000","sum"),original_negative=("baseline_5000","sum"),
        positive=("PIGT_50000","sum"),negative=("baseline_50000","sum"),
        new_positive=("new_PIGT","sum"),new_negative=("new_baseline","sum"),
        lost=("lost","sum"),ci_changed=("ci_changed","sum"))
    return paired,summary


@threadpool_limits.wrap(limits=1)
def run():
    start = perf_counter()
    verify_original()
    arrays = r.inputs()
    weights = r.verify()
    gates = r.support(arrays,weights)
    matched = r.point_checks(arrays)
    old = original()
    DEST.mkdir(exist_ok=True)
    cfg = dict(analysis=TAG,status="Exploratory only. Original Milestone 5 remains primary.",
               repetitions=REPS,min_valid=47500,batch=BATCH,seed=42,
               blocks=[7,14],fold_lengths=[121,123,122],sampling="paired noncircular moving blocks",
               test="two-sided centered plus-one, marginal percentile 95% CI, within-family Holm",
               families=r.FAMILIES,settings=r.SETTINGS,setting_axes=["days","weight_index","level_index"],
               weights=r.s.WEIGHTS,levels=r.e.LEVELS,scope="pooled",alpha=.05,
               original_inventory=next(iter(FROZEN.values())),
               note="primary is the original setting name only. Every 50000-draw result is post hoc.")
    write(DEST/"sensitivity_config.json",cfg)
    seven = multiplicities(7)
    then = perf_counter()
    region_rows(arrays,gates,seven,"primary",0)
    bench = perf_counter()-then
    proc = psutil.Process()
    print("Benchmark seconds, peak bytes",bench,proc.memory_info().peak_wset,flush=True)
    then = perf_counter()
    frames,digests = [],{}
    for setting,(block,_,_) in r.SETTINGS.items():
        draws = seven if block==7 else multiplicities(14)
        digests[block] = sha256(draws).hexdigest()
        frames.append(evaluate(arrays,gates,draws,setting))
        print(setting,len(frames[-1]),flush=True)
        del draws
    df = pd.concat(frames,ignore_index=True)
    paired,summary = compare(df,old)
    outputs = []
    for table,name in zip((df,paired,summary),TABLES):
        table.insert(0,"analysis",TAG)
        file = DEST/(name+".csv")
        table.to_csv(file,index=False,na_rep="NA")
        outputs.append(dict(**r.p.record(file),rows=len(table)))
    finish = perf_counter()
    verify_original()
    write(DEST/"reproducibility_inventory.json",dict(analysis=TAG,original=[r.p.record(f) for f in FROZEN],
          outputs=outputs,config=r.p.record(DEST/"sensitivity_config.json"),
          implementation=r.p.record(ROOT/"src/models/phase6_resolution.py"),
          point_rows=matched,count_sha256=digests,count_format="50000 x 366 uint8 C order, regenerated",
          versions=dict(numpy=np.__version__,pandas=pd.__version__),threads=1))
    print("analysis seconds, total seconds, peak bytes",finish-then,perf_counter()-start,
          proc.memory_info().peak_wset)


if __name__=="__main__":
    run()
