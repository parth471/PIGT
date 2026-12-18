"""Phase 5 Tier A only. Accumulate PIGT v3 over groups of at most four dates."""
import csv
import json
import math
import statistics
import subprocess
import sys
import time
from contextlib import nullcontext

import numpy as np
import psutil
import torch
from threadpoolctl import threadpool_limits

from .phase5_baselines import SmokeData, encode, labels, training_item
from .phase5_device_benchmark import SmokeV3, WORK, verify_subset
from .phase5_metrics import LINEAR, balanced_loss, physical, errors
from .phase5_preprocessing import save, table
from .phase5_raw import OUT, check, digest
from .phase5_train import RUN, checkpoint, restore, seed_all

FOLDER = WORK/"accumulation"
PASSES = 6


def contribution(linear, direction, encoded, mask, counts, stats):
    """Numerators for this microbatch, denominators for the actual optimizer group."""
    keep = mask[...,LINEAR]
    angular = mask[...,6]
    scale = linear.new_tensor(stats["targets"]["scale"])[LINEAR]
    delta = linear.new_tensor(stats["delta"]["scale"])[LINEAR]
    truth = torch.where(keep,encoded[...,:7],0.)
    squared = ((linear-truth)*(scale/delta)).square()
    fields = (squared*keep).reshape(-1,7).sum(0)/counts[LINEAR]
    angle = .5*(direction[angular]-encoded[...,7:][angular]).square().sum()/counts[6]
    offset = linear.new_tensor(stats["targets"]["offset"])[4:6]
    negative = torch.relu(-linear[...,4:6]-offset/scale[4:6])
    physics = negative[keep[...,4:6]].square().sum()/counts[4:6].sum()
    return (fields.sum()+angle)/8 + .05*physics


def groups(order):
    for i in range(0,len(order),4):
        yield order[i:i+4]


def setup(device):
    model = SmokeV3().to(device)
    opt = torch.optim.AdamW(model.parameters(),lr=.0015,weight_decay=.0001)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        opt,mode="min",factor=.5,patience=2,min_lr=.00001)
    return model,opt,scheduler


def inputs(items,stats,device):
    x,base = zip(*(encode(item,stats) for item in items))
    return (torch.as_tensor(np.stack(a),device=device) for a in (x,base))


def update(model,opt,data,graph,indices,micro,compare=False):
    check(1<=len(indices)<=4 and micro in (1,2,4),"Invalid optimizer group")
    device = graph[0].device
    items = [training_item(data,int(i)) for i in indices]
    masks = np.stack([v["valid_targets"] for v in items])
    totals = masks.sum(axis=(0,1))
    check(np.all(totals>0),"Missing entire effective-batch target")
    counts = torch.as_tensor(totals,device=device)
    opt.zero_grad(set_to_none=True)
    total = torch.zeros((),device=device)
    for i in range(0,len(items),micro):
        part = items[i:i+micro]
        x,base = inputs(part,data.stats,device)
        y = torch.as_tensor(np.stack([labels(v,data.stats) for v in part]),device=device)
        mask = torch.as_tensor(masks[i:i+micro],device=device)
        # Offload saved activations only for the conventional diagnostic reference.
        ctx = torch.autograd.graph.save_on_cpu() if compare and micro==4 else nullcontext()
        with ctx:
            out = model(x,*graph,base)
            loss = (balanced_loss(*out,y,mask,data.stats) if micro==4 else
                    contribution(*out,y,mask,counts,data.stats))
        loss.backward()
        total += loss.detach()
        del out,loss
    check(torch.isfinite(total).item(),"Nonfinite loss")
    check(all(p.grad is not None for p in model.parameters()),"Missing gradient")
    grad = vector(model,True) if compare else None
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
    opt.step()
    return total.item(),norm.item(),grad


def vector(model,grad=False):
    return torch.cat([(p.grad if grad else p.detach()).flatten() for p in model.parameters()]).cpu()


@torch.inference_mode()
def validate(model,data,graph,micro):
    check(data.split=="inner_validation" and len(data)==4,"Inner only")
    model.eval()
    predictions = []
    total = 0.
    elapsed = 0.
    for i in range(0,4,micro):
        tick = time.perf_counter()
        part = [data[j] for j in range(i,i+micro)]
        x,base = inputs(part,data.stats,graph[0].device)
        a,b = model(x,*graph,base)
        pred = physical(a.cpu().numpy(),b.cpu().numpy(),np.stack([v["x"][-1,:,6] for v in part]),data.stats)
        elapsed += time.perf_counter()-tick
        predictions.append(pred)
        for j,v in enumerate(part):
            errors(pred[j],v["y"],v["valid_targets"])
            y = torch.as_tensor(labels(v,data.stats),device=a.device)
            mask = torch.as_tensor(v["valid_targets"],device=a.device)
            total += balanced_loss(a[j],b[j],y,mask,data.stats).item()/4
    check(math.isfinite(total),"Nonfinite inner loss")
    return elapsed,total,np.concatenate(predictions)


def save_boundary(path,signature,state,epoch):
    model,opt,scheduler = state
    checkpoint(path,dict(signature=signature,epoch=epoch,model=model.state_dict(),
                         opt=opt.state_dict(),scheduler=scheduler.state_dict(),
                         cpu=torch.get_rng_state(),cuda=torch.cuda.get_rng_state()
                         if next(model.parameters()).is_cuda else None))


def recover(path,signature,device):
    record = restore(path,signature)
    state = setup(device)
    for module,key in zip(state,("model","opt","scheduler")):
        module.load_state_dict(record[key])
    torch.set_rng_state(record["cpu"])
    if record["cuda"] is not None:
        torch.cuda.set_rng_state(record["cuda"])
    return state,record["epoch"]


def epoch(state,train,inner,graph,micro,k):
    model,opt,scheduler = state
    model.train()
    order = np.random.default_rng(42+k).permutation(8)
    torch.cuda.synchronize()
    tick = time.perf_counter()
    logs = [update(model,opt,train,graph,g,micro)[:2] for g in groups(order)]
    torch.cuda.synchronize()
    duration = time.perf_counter()-tick
    val,score,preds = validate(model,inner,graph,micro)
    scheduler.step(score)
    check(scheduler.last_epoch==k+1,"Scheduler count")
    check(all(s["step"].item()==2*(k+1) for s in opt.state.values()),"Optimizer count")
    return duration,val,logs,preds


def benchmark(train,inner,graph,micro,free):
    state = setup("cuda")
    path = FOLDER/f"micro{micro}.pt"
    signature = f"F1-42-{micro}-"+digest(RUN/"scaler.json")+digest(RUN/"graph.npz")
    rows = []
    for k in range(PASSES):
        torch.cuda.reset_peak_memory_stats()
        duration,val,logs,preds = epoch(state,train,inner,graph,micro,k)
        row = dict(scope="Tier A engineering only",microbatch=micro,steps=4//micro,
                   effective_batch=4,epoch=k+1,updates=2*(k+1),train_window_s=duration/8,
                   train_epoch_s=duration,validation_4_s=val,
                   peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                   peak_reserved_bytes=torch.cuda.max_memory_reserved(),
                   end_allocated_bytes=torch.cuda.memory_allocated(),
                   peak_ram_bytes=psutil.Process().memory_info().peak_wset,
                   initial_free_bytes=free,max_grad_norm=max(z[1] for z in logs),
                   finite=True,recovery_exact=None)
        rows.append(row)
        print(row,flush=True)
        if row["peak_reserved_bytes"]>free:
            raise torch.cuda.OutOfMemoryError("Reservation exceeds initial free memory")
        if k==0:
            save_boundary(path,signature,state,1)
            first = preds
        if k==1:
            second = preds,vector(state[0]),logs
    # Replay one update group pair from a fresh model and optimizer after timing.
    del state
    restored,k = recover(path,signature,"cuda")
    np.testing.assert_array_equal(validate(restored[0],inner,graph,micro)[2],first)
    _,_,logs,preds = epoch(restored,train,inner,graph,micro,k)
    np.testing.assert_array_equal(preds,second[0])
    check(torch.equal(vector(restored[0]),second[1]) and logs==second[2],"Recovery drift")
    rows[-1]["recovery_exact"] = True
    table("gradient_accumulation_benchmark",rows)


def difference(a,b):
    d = (a-b).double()
    return dict(max_abs=d.abs().max().item(),relative_l2=(d.norm()/a.double().norm()).item())


def compare(train,graph,micro):
    order = np.random.default_rng(42).permutation(8)[:4]
    results = []
    for size in (4,micro):
        seed_all(4)
        model,opt,_ = setup("cuda")
        model.eval()  # gradients enabled, stochastic layers disabled for this check only
        start = vector(model)
        loss,norm,grad = update(model,opt,train,graph,order,size,compare=True)
        results.append((loss,norm,grad,vector(model)-start))
        del model,opt
    a,b = results
    result = dict(reference_loss=a[0],accumulated_loss=b[0],norms=[a[1],b[1]],
                  gradient=difference(a[2],b[2]),update=difference(a[3],b[3]))
    save(FOLDER/"equivalence.json",result)
    print(result,flush=True)


def worker(mode,micro):
    seed_all(4)
    verify_subset()
    free,_ = torch.cuda.mem_get_info()
    train,inner = SmokeData(RUN,"train"),SmokeData(RUN,"inner_validation")
    graph = [torch.as_tensor(train.graph[k],device="cuda")
             for k in ("edge_index","edge_attr","grad_weights")]
    if mode=="compare":
        compare(train,graph,micro)
    else:
        try:
            benchmark(train,inner,graph,micro,free)
        except torch.cuda.OutOfMemoryError as exc:
            print(exc,flush=True)
            sys.exit(42)


def read_table(name):
    with (OUT/(name+".csv")).open(newline="") as f:
        return list(csv.DictReader(f))


def finalize(seconds):
    rows = read_table("gradient_accumulation_benchmark")
    diff = json.loads((FOLDER/"equivalence.json").read_text())
    check(diff["gradient"]["relative_l2"]<1e-5 and diff["update"]["relative_l2"]<1e-4,
          "Review numerical drift before recommending CUDA")
    check(len(rows)==PASSES and rows[-1]["recovery_exact"]=="True","Incomplete smoke")
    for r in rows:
        r.update(benchmark_seconds=seconds,reference_loss=diff["reference_loss"],
                 accumulated_loss=diff["accumulated_loss"],
                 gradient_max_abs=diff["gradient"]["max_abs"],gradient_relative_l2=diff["gradient"]["relative_l2"],
                 update_max_abs=diff["update"]["max_abs"],update_relative_l2=diff["update"]["relative_l2"])
    table("gradient_accumulation_benchmark",rows)
    counts = {r["fold"]:int(r["usable"]) for r in read_table("preprocessing_summary")
              if r["split"]=="train"}
    budget = []
    for r in read_table("revised_compute_budget"):
        if r["recommended"]!="True":
            continue
        pigt = r["model"]=="pigt_v3"
        n = counts[r["fold"]]
        def passes(samples):
            return (n*statistics.mean(float(x["train_window_s"]) for x in samples),
                    49*statistics.mean(float(x["validation_4_s"]) for x in samples)/4)
        if pigt:
            train,val = passes(rows)
            warm = 30*sum(passes(rows[1:]))
            cap = 30*(train+val)
        else:
            train,val = float(r["train_pass_s"]),float(r["inner_pass_s"])
            cap = warm = float(r["cap_s"])
        budget.append(dict(scope="Tier B projection",fold=r["fold"],model=r["model"],
            device="cuda" if pigt else r["device"],windows=n,effective_batch=r["batch"],
            microbatch=rows[0]["microbatch"] if pigt else r["batch"],
            accumulation_steps=rows[0]["steps"] if pigt else (1 if r["batch"] else ""),
            train_pass_s=train,inner_pass_s=val,cap_s=cap,warm_s=warm,
            previous_cap_s=r["cap_s"],fallback_device="cpu"))
    table("final_compute_budget",budget)


def main():
    FOLDER.mkdir(parents=True,exist_ok=True)
    start = time.monotonic()
    def run(mode,size):
        return subprocess.run([sys.executable,"-m","src.models.phase5_accumulation",mode,str(size)],
                              timeout=max(.01,300-(time.monotonic()-start))).returncode
    micro = 2
    status = run("measure",micro)
    if status==42:
        micro = 1
        status = run("measure",micro)
    check(status==0,"Smoke failed")
    check(run("compare",micro)==0,"Comparison failed")
    seconds = time.monotonic()-start
    finalize(seconds)
    print("Benchmark seconds",seconds)


if __name__=="__main__":
    if len(sys.argv)==1:
        main()
    else:
        with threadpool_limits(limits=4):
            worker(sys.argv[1],int(sys.argv[2]))
