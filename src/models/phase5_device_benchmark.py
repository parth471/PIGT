"""Isolated Tier A timing probes. Run with python -m src.models.phase5_device_benchmark."""
import argparse
import csv
import json
import subprocess
import sys
import time

import numpy as np
import psutil
import torch
from threadpoolctl import threadpool_limits

from .phase5_baselines import MODELS, SmokeData, encode, labels, training_item
from .phase5_metrics import balanced_loss, physical, errors
from .phase5_preprocessing import table, save
from .phase5_raw import OUT, ROOT, digest, check
from .phase5_train import RUN, seed_all
from .pigt_v2 import PIGTv2

WORK = ROOT/"data/phase5/device_benchmark"
BATCHES = (1,2,4)
NAMES = ("gru","dlinear","stgcn","pigt_v3")
SCOPE = "F1 seed 42 engineering diagnostic"


class SmokeV3(PIGTv2):
    """Same constructor as pigt_v3.PIGTv3 without historical evaluation imports."""
    def __init__(self):
        super().__init__(hidden=32,transformer_layers=1,use_skip=False)
        del self.linear_skip, self.dir_skip


def verify_subset():
    cfg = json.loads((OUT/"baseline_execution_config.json").read_text())
    check(json.loads((RUN/"scaler.json").read_text()) == cfg["smoke_statistics"],"Scaler mismatch")
    check(digest(RUN/"graph.npz") == cfg["graph_sha256"],"Graph mismatch")
    check(cfg["wind"]=="B" and cfg["seed"]==42 and cfg["fold"]=="F1","Wrong experiment")


def graph_probe(device):
    """Exercise repeated indices and gradients with strict deterministic algorithms."""
    idx = torch.tensor([0,1,1,0],device=device)
    def once():
        x = torch.arange(8.,device=device).reshape(4,2).requires_grad_()
        y = x.new_zeros((2,2)).index_add_(0,idx,x)
        y.square().sum().backward()
        return y.detach().cpu(),x.grad.cpu()
    a,b = once(),once()
    check(all(torch.equal(i,j) for i,j in zip(a,b)) and a[0].tolist()==[[6,8],[6,8]],
          "Graph reduction probe failed")


def trial(name, batch, device):
    check(name in NAMES and batch in BATCHES and device in ("cpu","cuda"),"Invalid trial")
    seed_all(4)
    verify_subset()
    graph_probe(device)
    data = SmokeData(RUN,"train")
    inner = SmokeData(RUN,"inner_validation")
    stats = data.stats
    graph = [torch.as_tensor(data.graph[k],device=device)
             for k in ("edge_index","edge_attr","grad_weights")]
    model = (SmokeV3 if name=="pigt_v3" else MODELS[name])().to(device)
    optimizer = torch.optim.AdamW(model.parameters(),lr=.0015,weight_decay=.0001)

    def tensor(parts):
        return torch.as_tensor(np.stack(parts),device=device)

    def forward(items):
        inputs,base = zip(*(encode(item,stats) for item in items))
        return model(tensor(inputs),*graph,tensor(base))

    def sync():
        if device=="cuda":
            torch.cuda.synchronize()

    order = np.random.default_rng(42).permutation(8)
    model.train()
    sync()
    tick = time.perf_counter()
    for i in range(0,8,batch):
        items = [training_item(data,int(j)) for j in order[i:i+batch]]
        optimizer.zero_grad(set_to_none=True)
        y = tensor([labels(item,stats) for item in items])
        valid = tensor([item["valid_targets"] for item in items])
        loss = balanced_loss(*forward(items),y,valid,stats)
        check(torch.isfinite(loss).item(),"Nonfinite loss")
        loss.backward()
        check(all(p.grad is not None for p in model.parameters()),"Missing gradient")
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        optimizer.step()
    sync()
    elapsed = time.perf_counter()-tick
    model.eval()
    validation = 0.
    with torch.inference_mode():
        for i in range(0,4,batch):
            tick = time.perf_counter()
            items = [inner[j] for j in range(i,i+batch)]
            linear, pair = (a.cpu().numpy() for a in forward(items))
            pred = physical(linear,pair,np.stack([x["x"][-1,:,6] for x in items]),stats)
            sync()
            validation += time.perf_counter()-tick
            for p,item in zip(pred,items):
                errors(p,item["y"],item["valid_targets"])
    return dict(train_epoch_s=elapsed,train_window_s=elapsed/8,validation_4_s=validation,
                parameters=sum(p.numel() for p in model.parameters()),finite=True,status="ok")


def worker(name,batch,device):
    row = dict(scope=SCOPE,model=name,batch=batch,device=device,status="failed",detail="",
               train_epoch_s=None,train_window_s=None,validation_4_s=None,parameters=None,
               finite=None,peak_ram_bytes=None,allocated_bytes=None,reserved_bytes=None,
               cpu_over_gpu=None)
    try:
        with threadpool_limits(limits=4):
            row.update(trial(name,batch,device))
    except (RuntimeError,MemoryError,ValueError) as exc:
        row["status"] = "oom" if isinstance(exc,(torch.cuda.OutOfMemoryError,MemoryError)) else "failed"
        row["detail"] = str(exc)[:500]
    if device=="cuda" and torch.cuda.is_available():
        row.update(allocated_bytes=torch.cuda.max_memory_allocated(),
                   reserved_bytes=torch.cuda.max_memory_reserved())
    row["peak_ram_bytes"] = getattr(psutil.Process().memory_info(),"peak_wset",None)
    save(WORK/"trial.json",row)


def projections(rows):
    available = json.loads((OUT/"cuda_environment.json").read_text()).get("free_vram_bytes")
    with (OUT/"preprocessing_summary.csv").open(newline="") as f:
        counts = {x["fold"]:int(x["usable"]) for x in csv.DictReader(f) if x["split"]=="train"}
    with (OUT/"training_runtime_estimates.csv").open(newline="") as f:
        fixed = [x for x in csv.DictReader(f) if x["model"] in ("ridge","persistence")]
    for fold,n in counts.items():
        for name in NAMES:
            choices = [x for x in rows if x["model"]==name and x["status"]=="ok" and x["batch"]==4]
            # WDDM can complete a trial even when the allocator exceeds local VRAM.
            eligible = [x for x in choices if x["device"]=="cpu" or
                        (available and 0 < x.get("reserved_bytes",0) <= available)]
            for r in choices:
                train = n*r["train_window_s"]
                val = 49*r["validation_4_s"]/4
                best = min(eligible,key=lambda a:n*a["train_window_s"]+49*a["validation_4_s"]/4,
                           default=None)
                yield dict(scope="30 epoch cap projection",fold=fold,model=name,device=r["device"],
                           batch=4,train_pass_s=train,inner_pass_s=val,cap_s=30*(train+val),
                           recommended=r is best,within_memory_budget=r in eligible)
        for r in fixed:
            if r["fold"]==fold:
                yield dict(scope="Milestone 4A projection",fold=fold,model=r["model"],device="cpu",
                           batch=None,train_pass_s=r["train_seconds_one_pass"],
                           inner_pass_s=r["inner_seconds_one_pass"],
                           cap_s=r["train_plus_inner_seconds_at_cap"],recommended=True,
                           within_memory_budget=True)


def cuda_preflight():
    check(torch.cuda.is_available(),"CUDA unavailable")
    seed_all(4)
    graph_probe("cuda")
    # Verify deterministic forward and backward kernels before timing a full graph.
    x = torch.eye(4,device="cuda",requires_grad=True)
    (x @ x).sum().backward()
    check(torch.all(x.grad==2).item(),"CUDA matmul gradient")
    free,total = torch.cuda.mem_get_info()
    check(free >= 512*2**20,"Insufficient initial VRAM headroom")
    path = OUT/"cuda_environment.json"
    info = json.loads(path.read_text())
    info.update(installation="verified",cuda_verified=True,torch_cuda=str(torch.__version__),
                runtime=torch.version.cuda,device=torch.cuda.get_device_name(),
                free_vram_bytes=free,total_vram_bytes=total,deterministic_graph_probe=True)
    save(path,info)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device",choices=["cpu","cuda"],default="cpu")
    parser.add_argument("--trial",nargs=2)
    args = parser.parse_args()
    device = args.device
    if args.trial:
        worker(args.trial[0],int(args.trial[1]),device)
        return
    WORK.mkdir(parents=True,exist_ok=True)
    exhausted = set()
    rows = []
    elapsed = 0.
    start = time.perf_counter()
    if device=="cuda":
        saved = json.loads((WORK/"cpu.json").read_text())
        rows,elapsed = saved["rows"],saved["elapsed"]
        subprocess.run([sys.executable,"-c",
                        "from src.models.phase5_device_benchmark import cuda_preflight; cuda_preflight()"],
                       check=True,timeout=max(.01,900-elapsed))
    deadline = start+900-elapsed
    for batch in BATCHES:
        for name in NAMES:
            if name in exhausted:
                continue
            print(device,name,batch,flush=True)
            subprocess.run([sys.executable,"-m","src.models.phase5_device_benchmark","--device",
                            device,"--trial",name,str(batch)],check=True,
                           timeout=max(.01,deadline-time.perf_counter()))
            row = json.loads((WORK/"trial.json").read_text())
            if row["status"]!="ok":
                print(row["detail"],flush=True)
                exhausted.add(name)
            elif device=="cuda":
                cpu = next((x for x in rows if x["model"]==name and x["batch"]==batch
                            and x["device"]=="cpu" and x["status"]=="ok"),None)
                if cpu:
                    row["cpu_over_gpu"] = cpu["train_epoch_s"]/row["train_epoch_s"]
            rows.append(row)
            table("device_benchmark",rows)
            save(WORK/(device+".json"),dict(rows=rows,elapsed=elapsed+time.perf_counter()-start))
    table("revised_compute_budget",list(projections(rows)))
    if device=="cuda":
        path = OUT/"cuda_environment.json"
        info = json.loads(path.read_text())
        info["gpu_trials"] = sum(r["device"]=="cuda" for r in rows)
        save(path,info)
    print("Cumulative benchmark seconds",elapsed+time.perf_counter()-start)


if __name__=="__main__":
    main()
