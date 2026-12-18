"""Build observation-only Milestone 2 products. No forecast scores."""
import csv
import numpy as np
from . import phase6_audit as a, phase6_regions as r, phase6_events as e
from .phase5_queue import ROOT, OUT, FOLDS, read, write, sha, require, folder

DATA = ROOT/"data/phase6"
DEST = a.DEST
STATS = dict(primary_weight="cos(latitude)",sensitivity_weight="equal nodes",
    seed=42,repetitions=5000,blocks_days=[7,14],confidence=.95,alpha=.05,
    resampling="paired noncircular moving blocks of whole fields within each fold",
    families={"regional_MAE":280,"regional_RMSE":280,"aggregate_skill":70,
              "conditional_MAE":770,"conditional_RMSE":770,"detection_CSI":280},
    confirmatory="pooled primary settings only, Holm within each family",
    min_node_days=100,min_dates=20,min_nodes=10,min_occupied_7day_bins=4,
    min_valid_fraction=.95,min_folds_pooled=2,
    invalid="exclude undefined draws and report fraction; suppressed tests enter Holm as p=1",
    episodes="consecutive dates with any regional event, one inactive date breaks run, split at folds")


def verify():
    inventory = DEST/"scientific_artifact_inventory.json"
    old = read(inventory)
    require(old["phase5_commit"]==a.BASE and old["phase5_inventory_sha256"]==a.DIGEST
            and old["verified"]==a.inventories(),"Inventory mismatch")
    graphs,geo = a.geography()
    runs,folds,_ = a.experiments(graphs)
    require(old==dict(phase5_commit=a.BASE,phase5_inventory_sha256=a.DIGEST,
        verified=old["verified"],historical_audit=23,configuration="B",seed=42,
        targets=a.TARGETS,units=a.UNITS,spatial=geo,folds=folds,raw=a.raw_sources(),
        experiments=runs),"Milestone 1 content mismatch")
    return graphs,sha(inventory)


def selection(rows,fold,usable,outer):
    train = a.training_dates(rows,fold,usable)
    expected = [z for z in rows if z["fold"]==fold and z["split"]=="outer_evaluation"]
    np.testing.assert_array_equal(outer,np.array([z["target_date"] for z in expected],dtype="datetime64[D]"))
    last = str(a.START+train[-1])
    end = next(z["input_end"] for z in rows if z["fold"]==fold and z["split"]=="train"
               and z["target_date"]==last)
    require(np.datetime64(end)+1==a.START+train[-1]<outer[0],"Feature/target cutoff")
    return train,end,last


def record(path):
    return dict(path=path.relative_to(ROOT).as_posix(),bytes=path.stat().st_size,sha256=sha(path))


def generate(fold,g,rows,raw,area,masks,summary):
    path = DATA/fold
    path.mkdir(exist_ok=True)
    source = folder(fold,"persistence")/"outer_evaluation"
    def load(k):
        return np.load(source/(k+".npy"),mmap_mode="r")
    dates,y,v = map(load,["dates","truth","valid"])
    train,end,last = selection(rows,fold,np.load(a.CACHE/fold/"usable_days.npy"),dates)
    cut,count = e.fit(raw,train,g["indices"])
    again,counts = e.fit(raw,train,g["indices"],tile=384)
    np.testing.assert_array_equal(cut,again)
    np.testing.assert_array_equal(count,counts)
    result = dict(feature_end=end,target_end=last,first_target=str(a.START+train[0]),
                  training_days=len(train),minimum=count.min(0).tolist(),maximum=count.max(0).tolist(),
                  shared_observations={k:sha(source/(k+".npy")) for k in ["dates","valid","truth"]})
    for k,x in dict(thresholds=cut,counts=count,nodes=g["nodes"],dates=dates,train_dates=a.START+train).items():
        file = path/(k+".npy")
        np.save(file,x)
        result[k] = record(file)
    for level,(name,quantiles) in enumerate(e.LEVELS.items()):
        file = path/(name+".npy")
        shape = (*y.shape[:2],len(e.EVENTS))
        mm = np.lib.format.open_memmap(file,mode="w+",dtype="u1",shape=shape)
        for i in range(0,len(y),7):
            s = slice(i,i+7)
            mm[s] = e.classify(y[s],v[s],cut[level])
        mm.flush()
        del mm
        mm = np.load(file,mmap_mode="r")
        for i in range(0,len(y),11):
            s = slice(i,i+11)
            np.testing.assert_array_equal(mm[s],e.classify(y[s],v[s],cut[level]))
        result[name] = record(file)
        for j,event in enumerate(e.EVENTS):
            for region,keep in masks.items():
                summary.append([fold,name,event,region,*r.summarize(mm[:,:,j][:,keep],area[keep])])
    return result


def run():
    graphs,digest = verify()
    print("Milestone 1 verified",flush=True)
    DATA.mkdir(exist_ok=True)
    ignore = DATA/".gitignore"
    if not ignore.exists():
        ignore.write_text("*\n",encoding="ascii")
    require(ignore.read_text().strip()=="*","Review local data exclusion")
    static = graphs["F1"]["static"]
    area,masks = r.regions(static)
    a.table("spatial_regions.csv",["region","rule"],r.RULES.items())
    a.table("regional_support.csv","region nodes node_pct approx_km2 area_pct lat_min lat_max lon_min lon_max depth_min_m depth_q25_m depth_median_m depth_q75_m depth_max_m depth_mean_m".split(),
            r.describe(static,area,masks))
    write(DEST/"extreme_event_definitions.json",dict(levels=e.LEVELS,fields=e.FIELDS,
          events=e.EVENTS,interpolation="linear",ties="excluded from tails",minimum=e.MIN_TRAIN,
          codes={"0":"eligible negative","1":"event","255":"invalid"},
          threshold_axes=["level","lower_upper","node","field"],mask_axes=["date","node","event"],
          event_order=list(e.EVENTS),level_order=list(e.LEVELS)))
    write(DEST/"statistical_analysis_config.json",STATS)
    write(DEST/"phase6_experiment_config.json",dict(milestone=2,phase5=a.BASE,audit_sha256=digest,
          configuration="B",seed=42,folds=FOLDS,targets=a.TARGETS,units=a.UNITS,
          models=[*a.q.MODELS,a.p.MODEL],calendar_sha256=sha(OUT/"fold_windows.csv"),
          region_rules=r.RULES,area_radius_km=6371.0088,spacing_degrees=1/12,
          fitting="usable train targets only",tile=256,chunk_days=7))
    raw = np.load(a.CACHE/"daily.npy",mmap_mode="r")
    with (OUT/"fold_windows.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    summary,inventory = [],{}
    for f in FOLDS:
        inventory[f] = generate(f,graphs[f],rows,raw,area,masks,summary)
        print(f,inventory[f]["feature_end"],inventory[f]["target_end"],flush=True)
    a.table("event_support_summary.csv",
            "fold level event region eligible_node_days event_node_days dates affected_nodes union_km2 km2_days peak_daily_km2 node_day_pct area_time_pct episodes longest_days occupied_week_bins".split(),summary)
    write(DEST/"extreme_threshold_inventory.json",inventory)


if __name__=="__main__":
    run()
