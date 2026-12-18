"""Standalone Phase 5 baseline queue. Standard library only."""
import argparse
import contextlib
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import uuid

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT/"results/phase5_temporal_generalization"
BASE = ROOT/"data/phase5/full_fold/B/seed42"
PLAN = OUT/"full_fold_execution_config.json"
STATUS = OUT/"experiment_status.csv"
STOP = BASE/"stop.request"
FOLDS = ("F1","F2","F3")
MODELS = ("persistence","ridge","gru","dlinear","stgcn")
FILES = ("phase5_queue","phase5_full_fold","phase5_train","phase5_metrics","phase5_baselines",
         "phase3_baselines","phase5_dataset","phase5_raw","phase5_split_design")
SPLITS = ("inner_validation","outer_evaluation")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1048576),b""):
            h.update(chunk)
    return h.hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def atomic(path, text):
    tmp = path.with_name(path.name+"."+uuid.uuid4().hex+".tmp")
    with tmp.open("x",encoding="utf8",newline="") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(path)


def write(path, obj):
    atomic(path,json.dumps(obj,indent=2,allow_nan=False)+"\n")


@contextlib.contextmanager
def lock(path):
    # Kernel releases the lock even after forced process termination.
    with path.open("a+b") as f:
        f.seek(0)
        if os.name=="nt":
            import msvcrt
            msvcrt.locking(f.fileno(),msvcrt.LK_NBLCK,1)
        else:
            import fcntl
            fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        yield


def plan():
    cfg = read(PLAN)
    for file, expected in cfg["inputs"].items():
        require(sha(OUT/file)==expected,"Changed frozen input "+file)
    require(tuple(cfg["devices"])==MODELS and cfg["seed"]==42 and cfg["wind"]=="B","Plan mismatch")
    exp = read(OUT/"experiment_config.json")
    require(all(cfg[k]==exp[k] for k in ("features","targets","folds","neural","ridge"))
            and cfg["epochs"]==exp["tiers"]["B"]["epochs"]==30
            and cfg["neural"]["batch_size"]==4, "Frozen scientific settings differ")
    require(cfg["devices"]==dict(persistence="cpu",ridge="cpu",gru="cuda",dlinear="cpu",
                                 stgcn="cuda"),"Unexpected device plan")
    with (OUT/"preprocessing_summary.csv").open(newline="") as f:
        support = {(r["fold"],r["split"]):int(r["usable"]) for r in csv.DictReader(f)}
    require(cfg["counts"]=={f:[support[f,s] for s in ("train",*SPLITS)] for f in FOLDS},
            "Usable counts differ")
    return cfg


def signature():
    sources = {n:sha(Path(__file__).with_name(n+".py")) for n in FILES}
    sources["plan"] = sha(PLAN)
    return hashlib.sha256(json.dumps(sources,sort_keys=True).encode()).hexdigest()


def folder(fold,name):
    require(fold in FOLDS and name in MODELS,"Unknown run")
    return BASE/fold/name


def required_files():
    files = {"best.pt","history.json","config.json","runtime.json","nodes.npy","frozen.json"}
    for split in SPLITS:
        files.update(split+"/"+n for n in ("predictions.npy","truth.npy","valid.npy","dates.npy",
                     "daily_mae.npy","daily_mse.npy","metrics.json"))
    return files


def verify(path,fold,name):
    record = read(path/"complete.json")
    require((record["fold"],record["model"],record["signature"])==(fold,name,signature()),
            "Completion identity mismatch")
    require(set(record["files"])==required_files(),"Incomplete file list")
    for file,h in record["files"].items():
        require(sha(path/file)==h,"Damaged artifact "+file)
    cfg = read(path/"config.json")
    require(cfg["fold"]==fold and cfg["model"]==name and cfg["signature"]==signature(),
            "Configuration mismatch")
    require(sha(path/"best.pt")==read(path/"frozen.json")["best_sha256"],"Best mismatch")
    return record


def progress(path,stage,**fields):
    row = dict(time=time.strftime("%Y-%m-%dT%H:%M:%S"),stage=stage,**fields)
    write(path/"progress.json",row)
    with (path/"progress.log").open("a",encoding="utf8") as f:
        print(json.dumps(row),file=f)
    print(path.parent.name,path.name,row,flush=True)


def snapshot(selected=(),deep=False):
    buf = io.StringIO()
    writer = csv.writer(buf,lineterminator="\n")
    writer.writerow(["fold","model","status","stage","epoch","elapsed_s","eta_s","last_update"])
    errors = []
    cfg = read(PLAN)
    for f in FOLDS:
        for n in MODELS:
            path = folder(f,n)
            info = read(path/"progress.json") if (path/"progress.json").exists() else {}
            status = "incomplete" if path.exists() else "pending"
            if (path/"complete.json").exists():
                status = "complete"
                if deep and (f,n) in selected:
                    try:
                        verify(path,f,n)
                        status = "verified"
                    except (OSError,ValueError,KeyError) as exc:
                        status = "invalid"
                        errors.append(str(exc))
            if (f,n) in selected:
                print(f,n,status,info or cfg["devices"][n])
                if deep and status!="verified":
                    errors.append(f+" "+n+" "+status)
            writer.writerow([f,n,status]+[info.get(k,"") for k in
                            ("stage","epoch","elapsed_s","eta_s","time")])
    atomic(STATUS,buf.getvalue())
    require(not errors,"Verification failed: "+str(errors))


def disk_check(cfg,jobs):
    # Per node and target: prediction and truth float32 plus bool support.
    need = sum((49+cfg["counts"][f][2])*12225*8*9 + 32*2**20 for f,n in jobs)
    require(shutil.disk_usage(ROOT).free >= need+2**30,"Insufficient disk space including 1 GiB reserve")
    return need


def python_for(device):
    env = ".venv_cuda" if device=="cuda" else ".venv"
    return ROOT/env/("Scripts/python.exe" if os.name=="nt" else "bin/python")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("run","resume","status","verify","stop","preflight"))
    parser.add_argument("--fold",choices=FOLDS)
    parser.add_argument("--model",choices=MODELS)
    parser.add_argument("--cpu",action="store_true",help="Explicit CPU fallback for selected runs")
    args = parser.parse_args()
    selected = [(f,n) for f in FOLDS for n in MODELS if args.fold in (None,f) and args.model in (None,n)]
    if args.action=="stop":
        BASE.mkdir(exist_ok=True,parents=True)
        STOP.touch()
        print("Stop requested at next safe boundary")
        return
    if args.action=="status":
        snapshot(selected)
        return
    cfg = plan()
    if args.action=="verify":
        snapshot(selected,True)
        return
    BASE.mkdir(exist_ok=True,parents=True)
    with lock(BASE/"queue.lock"):
        pending = []
        for f,n in selected:
            path = folder(f,n)
            if (path/"complete.json").exists():
                verify(path,f,n)
                print("Verified, skipping",f,n)
                continue
            if path.exists() and args.action=="run":
                raise ValueError("Incomplete run exists. Use resume for "+str(path))
            device = "cpu" if args.cpu else cfg["devices"][n]
            require(python_for(device).is_file(),"Missing interpreter "+str(python_for(device)))
            pending.append((f,n,device))
        need = disk_check(cfg,[(f,n) for f,n,_ in pending])
        print(len(pending),"pending. Planned bytes before reserve",need,flush=True)
        if args.action=="preflight":
            for device in sorted({d for _,_,d in pending}):
                subprocess.run([str(python_for(device)),"-m","src.models.phase5_full_fold","check",device],
                               cwd=ROOT,check=True)
            for file,meta in read(OUT/"preprocessing_manifest.json")["files"].items():
                require(sha(ROOT/"data/phase5/B"/file)==meta["sha256"],"Cache mismatch "+file)
            print("Preflight passed")
            return
        if STOP.exists():
            require(args.action=="resume","Stop requested. Use resume")
            STOP.unlink()
        try:
            for f,n,device in pending:
                if STOP.exists():
                    break
                command = [str(python_for(device)),"-m","src.models.phase5_full_fold",
                           args.action,device,f,n]
                result = subprocess.run(command,cwd=ROOT)
                if result.returncode==75:
                    break
                result.check_returncode()
                verify(folder(f,n),f,n)
                snapshot()
        finally:
            snapshot()


if __name__=="__main__":
    main()
