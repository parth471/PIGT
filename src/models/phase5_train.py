"""Controlled engineering diagnostics only. No full-fold or outer scoring entry point."""
import argparse
import csv
import json
import multiprocessing as mp
import os
from pathlib import Path
import platform
import random
import shutil
import subprocess
import time

import numpy as np
import psutil
import torch
from threadpoolctl import threadpool_limits

from .phase5_baselines import (INNER, MODELS, SAMPLE, TRAIN, SmokeData, predict,
                               prepare, ridge_fit, step)
from .phase5_metrics import errors
from .phase5_preprocessing import save, table
from .phase5_raw import CACHE, OUT, ROOT, check, digest
from .phase5_split_design import FEATURES

RUN = ROOT/"data/phase5/smoke/B/F1/seed42"
NAMES = ("persistence","ridge","gru","dlinear","stgcn")
LABEL = "Tier A engineering diagnostic only"
BUDGET = 900


def select_device(request):
    check(request in ("auto","cuda","cpu"),"Invalid device")
    if request == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA unavailable")
    return "cuda" if request != "cpu" and torch.cuda.is_available() else "cpu"


def seed_all(threads):
    check(1 <= threads <= psutil.cpu_count(), "Thread count")
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    torch.set_num_threads(threads)
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(42)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False


def hardware(device):
    cpu = platform.processor()
    if os.name == "nt":
        import winreg
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,
                            r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as k:
            cpu = winreg.QueryValueEx(k,"ProcessorNameString")[0].strip()
    gpu = None
    if shutil.which("nvidia-smi"):
        try:
            gpu = subprocess.check_output(["nvidia-smi",
                "--query-gpu=name,memory.total,memory.free,driver_version",
                "--format=csv"],text=True,timeout=10).strip()
        except (OSError,subprocess.SubprocessError):
            pass
    ram = psutil.virtual_memory()
    return dict(scope=LABEL, cpu=cpu, physical_cores=psutil.cpu_count(False),
                logical_cores=psutil.cpu_count(), available_logical=len(psutil.Process().cpu_affinity())
                if hasattr(psutil.Process(),"cpu_affinity") else psutil.cpu_count(),
                total_ram_bytes=ram.total, available_ram_bytes=ram.available,
                free_disk_bytes=shutil.disk_usage(ROOT).free, os=platform.platform(),
                python=platform.python_version(), torch=str(torch.__version__), nvidia_smi=gpu,
                cuda=torch.cuda.is_available(), supported=["cpu"]+(["cuda"] if torch.cuda.is_available() else []),
                selected=device)


def checkpoint(path, state):
    temp = path.with_suffix(".tmp")
    torch.save(state,temp)
    temp.replace(path)


def restore(path, signature):
    record = torch.load(path,map_location="cpu",weights_only=True)
    check(record["signature"] == signature,"Incompatible smoke checkpoint")
    return record


def progress(name, start, done, total, stage):
    elapsed = time.perf_counter()-start
    eta = elapsed*(total-done)/done
    line = f"{name} {stage} {done}/{total} elapsed={elapsed:.3f}s stage_eta={eta:.3f}s"
    print(line, flush=True)
    with (RUN/"progress.log").open("a",encoding="utf8") as log:
        print(line,file=log)


def run_model(name, device, threads, resume, signature):
    seed_all(threads)
    neural = name in MODELS
    if not neural:
        device = "cpu"
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    path = RUN/name
    path.mkdir(exist_ok=True)
    file = path/"smoke.pt"
    train = SmokeData(RUN,"train")
    edges = torch.as_tensor(train.graph["edge_index"],device=device,dtype=torch.long)
    params = 0
    elapsed = 0.
    model = None
    log = []
    if neural:
        model = MODELS[name]().to(device)
        params = sum(p.numel() for p in model.parameters())
        opt = torch.optim.AdamW(model.parameters(),lr=.0015,weight_decay=.0001)
        if resume and file.exists():
            saved = restore(file,signature)
            model.load_state_dict(saved["weights"])
            opt.load_state_dict(saved["optimizer"])
            log, elapsed = saved["log"], saved["elapsed"]
        begin = time.perf_counter()
        order = np.random.default_rng(42).permutation(8)
        for k in range(len(log),8):
            tick = time.perf_counter()
            loss, norm = step(model,opt,train,int(order[k]),edges)
            if device == "cuda":
                torch.cuda.synchronize()
            elapsed += time.perf_counter()-tick
            log.append(dict(date=TRAIN[order[k]],loss=loss,gradient_norm=norm))
            checkpoint(file,dict(signature=signature,weights=model.state_dict(),
                                 optimizer=opt.state_dict(),log=log,elapsed=elapsed))
            progress(name,begin,k+1,8,"train")
    elif name == "ridge":
        tick = time.perf_counter()
        model = ridge_fit(train)
        elapsed = time.perf_counter()-tick
        params = model.numel()
        checkpoint(file,dict(signature=signature,weights=model))
        progress(name,tick,8,8,"fit")
    valid = SmokeData(RUN,"inner_validation")
    predictions, metrics = [], []
    begin = time.perf_counter()
    inference = 0.
    for i in range(4):
        tick = time.perf_counter()
        item = valid[i]
        forecast = predict(name,model,item,train.stats,edges)
        inference += time.perf_counter()-tick
        predictions.append(forecast)
        metrics.append(errors(forecast,item["y"],item["valid_targets"]))
        progress(name,begin,i+1,4,"inner")
    if model is not None:
        weights = restore(file,signature)["weights"]
        if neural:
            model = MODELS[name]().to(device)
            model.load_state_dict(weights)
        else:
            model = weights
        for i in range(4):
            np.testing.assert_array_equal(predict(name,model,valid[i],train.stats,edges),predictions[i])
    mae, mse = np.mean(metrics,axis=0)
    check(np.isfinite(mae+mse).all(),"Nonfinite metrics")
    mem = psutil.Process().memory_info()
    row = dict(scope=LABEL,model=name,device=device,parameters=params,
               train_s_per_window=elapsed/8 if params else None,train_s_per_pass=elapsed if params else None,
               validation_s=inference,peak_working_set_bytes=getattr(mem,"peak_wset",None),
               peak_cuda_bytes=torch.cuda.max_memory_allocated() if device=="cuda" else None,
               checkpoint_bytes=file.stat().st_size if params else 0,forward=True,
               backward=True if neural else None,finite=True,reload_exact=True if params else None)
    for j,field in enumerate(FEATURES[:8]):
        row["mae_"+field] = float(mae[j])
        row["rmse_"+field] = float(np.sqrt(mse[j]))
    save(path/"diagnostic.json",row)


def worker(*args):
    with threadpool_limits(limits=args[2]):
        run_model(*args)


def estimates(rows):
    with (OUT/"preprocessing_summary.csv").open(newline="") as stream:
        counts = {r["fold"]:int(r["usable"]) for r in csv.DictReader(stream) if r["split"]=="train"}
    for fold, n in counts.items():
        for r in rows:
            name = r["model"]
            neural = name in MODELS
            factor = 12225/SAMPLE if name=="ridge" else 1
            train = n*(r["train_s_per_window"] or 0)*factor
            inner = 49*r["validation_s"]/4
            yield dict(scope="Extrapolation from Tier A only",fold=fold,model=name,windows=n,
                       train_seconds_one_pass=train,inner_seconds_one_pass=inner,
                       max_passes=30 if neural else 1,
                       train_plus_inner_seconds_at_cap=(train+inner)*(30 if neural else 1))


def main():
    start = time.perf_counter()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device",choices=["auto","cpu","cuda"],default="auto")
    parser.add_argument("--threads",type=int,default=4)
    parser.add_argument("--resume",action="store_true")
    args = parser.parse_args()
    device = select_device(args.device)
    seed_all(args.threads)
    profile = hardware(device)
    check(profile["available_ram_bytes"] >= 2*2**30 and profile["free_disk_bytes"] >= 2**29,
          "Insufficient free resources")
    save(OUT/"hardware_profile.json",profile)
    RUN.mkdir(exist_ok=True,parents=True)
    prepare(RUN)
    config = dict(scope=LABEL,fold="F1",seed=42,wind="B",models=NAMES,train=TRAIN,
                  inner_validation=INNER,outer_evaluation=[],batch_size=1,epochs=1,
                  threads=args.threads,device=device,workers=0,budget_seconds=BUDGET,
                  ridge_rows_per_window=SAMPLE,ridge_alpha=1,optimizer="AdamW",lr=.0015,
                  weight_decay=.0001,clip_norm=1.,physics_weight=.05,nodes=12225,edges=97800,
                  checkpoint_root=RUN.relative_to(ROOT).as_posix(),smoke_statistics=json.loads(
                      (RUN/"scaler.json").read_text()),graph_sha256=digest(RUN/"graph.npz"),
                  frozen_config_sha256=digest(OUT/"experiment_config.json"),
                  preprocessing_manifest_sha256=digest(OUT/"preprocessing_manifest.json"),
                  code={n:digest(Path(__file__).with_name(n+".py")) for n in
                        ("phase3_baselines","phase5_metrics","phase5_train","phase5_baselines")})
    save(OUT/"baseline_execution_config.json",config)
    signature = digest(OUT/"baseline_execution_config.json")
    rows = []
    context = mp.get_context("spawn")
    for name in NAMES:
        proc = context.Process(target=worker,args=(name,device,args.threads,args.resume,signature+name))
        proc.start()
        try:
            proc.join(max(0,BUDGET-(time.perf_counter()-start)))
            if proc.is_alive():
                raise TimeoutError(f"900 s budget exhausted at {name}")
            check(proc.exitcode == 0, f"{name} failed, see worker output")
        except BaseException as exc:
            if proc.is_alive():
                proc.terminate()
                proc.join()
            with (RUN/"progress.log").open("a") as log:
                print(name,repr(exc),file=log)
            raise
        rows.append(json.loads((RUN/name/"diagnostic.json").read_text()))
        table("smoke_test_results",rows)
    table("training_runtime_estimates",list(estimates(rows)))
    print(f"Smoke complete in {time.perf_counter()-start:.2f} s")


if __name__ == "__main__":
    mp.freeze_support()
    main()
