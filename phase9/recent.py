"""Research probe only. Never register these mixed ocean products for issuance."""
import json
import sys
import numpy as np
from .collect import CACHE
from .marine import PRODUCTS, ROOT
from .status import EVIDENCE
from .engine import Engine, p, UNITS
from .ingest import stage, ocean


def inspect(last,probe):
    paths,records,catalog = {},[],{}
    for dataset,variables in PRODUCTS.items():
        folder = ROOT/("probe" if probe and variables==["VHM0"] else "")/last/dataset
        record = json.loads((folder/"snapshot.json").read_text())
        path = folder/"input.nc"
        if p.digest(path).lower()!=record["sha256"]:
            raise ValueError("Ocean digest mismatch")
        records.append(record)
        paths.update({k:path for k in variables})
        if (ROOT/(dataset+".json")).exists():
            catalog[dataset] = json.loads((ROOT/(dataset+".json")).read_text())
    days = np.datetime64(last)+np.arange(-6,1)
    e = Engine("F3","cpu")
    water,_ = ocean(paths,days,e.graph["static"][:,1:])
    missing = (~np.isfinite(water)).sum((0,1)).tolist()
    info = dict(history_start=str(days[0]),history_end=last,fields=list(paths),
                ocean_missing=missing,latest_ocean_analysis=None,
                latest_atmospheric_analysis=last+"T18:00:00Z",published=None,
                result="Mixed ocean product withheld from issuance")
    print(info,flush=True)
    EVIDENCE.mkdir(exist_ok=True)
    (EVIDENCE/"marine.json").write_text(json.dumps(dict(records=records,catalog=catalog),indent=1))
    (EVIDENCE/"recent.json").write_text(json.dumps(info,indent=1))
    data,meta = stage(e,last,paths,CACHE)
    np.save(CACHE/(last+".npy"),data["x"])
    (EVIDENCE/"recent_gfs.json").write_text(json.dumps(meta["gfs"],indent=1))
    print(data["x"].shape)


def replay(last):
    p.seed_all(2)
    e = Engine("F3","cuda")
    x = np.load(CACHE/(last+".npy"))
    result = e.forecast("pigt_v3",x=x,dates=(np.datetime64(last)+np.arange(-6,1))[None],
                        features=e.features,nodes=e.nodes,units=UNITS)
    path = EVIDENCE/"recent.json"
    data = json.loads(path.read_text())
    assert data["history_end"]==last
    data.update(result="CUDA research replay only. Mixed ocean product withheld from issuance.",
                raw=result["before"],shape=list(x.shape),model=result["model"],fold=e.fold,
                tensor_sha256=p.digest(CACHE/(last+".npy")))
    path.write_text(json.dumps(data,indent=1))
    print(data)


if __name__=="__main__":
    if "--cuda" in sys.argv:
        replay(sys.argv[1])
    else:
        inspect(sys.argv[1],"--probe" in sys.argv)
