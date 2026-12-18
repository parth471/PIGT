"""Standalone seed-42 PIGT v3 orchestration. Baseline paths are read-only."""
import argparse
import csv
import hashlib
import io
import subprocess
from pathlib import Path

from . import phase5_queue as q

PLAN = q.OUT/"pigt_temporal_execution_config.json"
STATUS = q.OUT/"pigt_experiment_status.csv"
BASE = q.ROOT/"data/phase5/pigt_v3/B/seed42"
STOP = BASE/"stop.request"
MODEL = "pigt_v3"
ALIGN = ["nodes.npy"]+[s+"/"+k+".npy" for s in q.SPLITS for k in ("dates","truth","valid")]


def signature():
    names = ["phase5_accumulation","phase5_device_benchmark","pigt_v2",
             "phase5_pigt_queue","phase5_pigt_worker"]
    parts = [q.signature(),q.sha(PLAN)]+[q.sha(Path(__file__).with_name(n+".py")) for n in names]
    return hashlib.sha256("".join(parts).encode()).hexdigest()


def plan():
    cfg = q.read(PLAN)
    baseline = q.plan()
    for key in ("features","targets","units","neural","epochs","folds","counts","inputs",
                "nodes","edges","history","horizon","seed","wind","threads"):
        q.require(cfg[key]==baseline[key],"Changed protocol: "+key)
    q.require(cfg["baseline_signature"]==q.signature() and cfg["model"]==MODEL
              and cfg["microbatch"]==cfg["accumulation_steps"]==2,"Wrong v3 plan")
    return cfg


def aligned(files,ref):
    for k in ALIGN:
        q.require(files[k]==ref[k],"Baseline alignment mismatch: "+k)


def references(cfg):
    refs = {}
    for fold in q.FOLDS:
        for name in q.MODELS:
            path = q.folder(fold,name)
            q.require(q.sha(path/"complete.json")==cfg["baseline_manifests"][fold][name],
                      "Baseline manifest changed: "+str(path))
            files = q.verify(path,fold,name)["files"]
            aligned(files,refs.setdefault(fold,{k:files[k] for k in ALIGN}))
    return refs


def verify(path,fold,ref):
    record = q.read(path/"complete.json")
    q.require(record["signature"]==signature() and record["fold"]==fold and
              record["model"]==MODEL,"Wrong experiment identity")
    files = record["files"]
    q.require(set(files)==q.required_files(),"Incomplete export")
    aligned(files,ref)
    for k,v in files.items():
        q.require(q.sha(path/k)==v,"Damaged export: "+k)
    frozen = q.read(path/"frozen.json")
    history = q.read(path/"history.json")
    selected = min(history,key=lambda x:x["inner_loss"])["epoch"]
    q.require(selected==record["selected_epoch"]==frozen["selected_epoch"] and
              files["best.pt"]==frozen["best_sha256"] and
              files["history.json"]==frozen["history_sha256"],"Checkpoint selection mismatch")
    return record


def snapshot(folds,refs=None):
    buf = io.StringIO()
    writer = csv.writer(buf,lineterminator="\n")
    keys = ("stage","epoch","best","device","elapsed_s","eta_s","peak_allocated_bytes",
            "peak_reserved_bytes","time")
    writer.writerow(["fold","model","status",*keys])
    failures = []
    for f in q.FOLDS:
        path = BASE/f
        info = q.read(path/"progress.json") if (path/"progress.json").exists() else {}
        status = "incomplete" if path.exists() else "pending"
        if (path/"complete.json").exists():
            status = "complete"
            if refs is not None and f in folds:
                try:
                    verify(path,f,refs[f])
                    status = "verified"
                except (OSError,KeyError,ValueError) as exc:
                    status = "invalid"
                    failures.append(str(exc))
        if f in folds:
            print(f,status,info,flush=True)
            if refs is not None and status!="verified":
                failures.append(f+" "+status)
        writer.writerow([f,MODEL,status]+[info.get(k,"") for k in keys])
    q.atomic(STATUS,buf.getvalue())
    q.require(not failures,str(failures))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("preflight","run","resume","status","stop","verify"))
    parser.add_argument("--fold",choices=q.FOLDS)
    parser.add_argument("--cpu",action="store_true")
    args = parser.parse_args()
    folds = [args.fold] if args.fold else list(q.FOLDS)
    if args.action=="status":
        snapshot(folds)
        return
    BASE.mkdir(parents=True,exist_ok=True)
    if args.action=="stop":
        STOP.touch()
        print("Queue-wide stop requested at the next safe boundary.")
        return
    cfg = plan()
    refs = references(cfg)
    if args.action=="verify":
        snapshot(folds,refs)
        return
    device = "cpu" if args.cpu else "cuda"
    python = q.python_for(device)
    with q.lock(BASE/"queue.lock"):
        pending = []
        for fold in folds:
            path = BASE/fold
            if (path/"complete.json").exists():
                verify(path,fold,refs[fold])
                print("Verified and skipped",fold)
            else:
                q.require(args.action!="run" or not path.exists(),"Use resume for "+fold)
                pending.append(fold)
        if not pending:
            snapshot(folds,refs)
            return
        q.require(python.is_file(),"Missing interpreter "+str(python))
        needed = q.disk_check(cfg,[(f,MODEL) for f in pending])
        print("15 baseline manifests verified. Pending",pending,"bytes plus 1 GiB reserve",needed,flush=True)
        command = [str(python),"-m","src.models.phase5_pigt_worker"]
        if args.action=="preflight":
            subprocess.run(command+["check",device],cwd=q.ROOT,check=True)
            for name,item in q.read(q.OUT/"preprocessing_manifest.json")["files"].items():
                q.require(q.sha(q.ROOT/"data/phase5/B"/name)==item["sha256"],"Cache mismatch "+name)
            print("Preflight passed")
            return
        if STOP.exists():
            q.require(args.action=="resume","Stop requested. Use resume")
            STOP.unlink()
        try:
            for fold in pending:
                if STOP.exists():
                    break
                result = subprocess.run(command+[args.action,device,fold],cwd=q.ROOT)
                if result.returncode==75:
                    break
                result.check_returncode()
                verify(BASE/fold,fold,refs[fold])
                snapshot(folds)
        finally:
            snapshot(folds)


if __name__=="__main__":
    main()
