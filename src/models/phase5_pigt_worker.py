"""Phase 5 standalone v3. No ensemble or hybrid path."""
import copy
import math
import sys
import time

import numpy as np
import psutil
import torch
from threadpoolctl import threadpool_limits

from . import phase5_accumulation as acc
from . import phase5_full_fold as base
from . import phase5_pigt_queue as queue
from . import phase5_queue as q
from .phase5_baselines import labels
from .phase5_dataset import Phase5Dataset
from .phase5_device_benchmark import SmokeV3, graph_probe
from .phase5_metrics import balanced_loss, errors, physical
from .phase5_train import checkpoint, restore, seed_all, select_device


def gpu_stats(device):
    if device!="cuda":
        return dict(peak_allocated_bytes=None,peak_reserved_bytes=None)
    return dict(peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                peak_reserved_bytes=torch.cuda.max_memory_reserved())


def graph_for(data,device):
    return tuple(torch.as_tensor(data.graph[key],device=device)
                 for key in ("edge_index","edge_attr","grad_weights"))


def split_guard(data,split):
    q.require(len(data.usable_indices)>0 and all(row["split"]==split for row in data.rows),
              "Wrong split for "+split)


def group_step(model,opt,items,stats,graph):
    """The smoke updater's numerator and denominators, without its eight-date restriction."""
    q.require(1<=len(items)<=4,"Bad effective batch")
    device = graph[0].device
    masks = np.stack([item["valid_targets"] for item in items])
    counts = masks.sum((0,1))
    q.require((counts>0).all(),"Unsupported target in effective batch")
    counts = torch.as_tensor(counts,device=device)
    total = torch.zeros((),device=device)
    opt.zero_grad(set_to_none=True)
    for i in range(0,len(items),2):
        pair = items[i:i+2]
        x,persistence = acc.inputs(pair,stats,device)
        y = torch.as_tensor(np.stack([labels(item,stats) for item in pair]),device=device)
        mask = torch.as_tensor(masks[i:i+2],device=device)
        loss = acc.contribution(*model(x,*graph,persistence),y,mask,counts,stats)
        loss.backward()
        total += loss.detach()
    q.require(torch.isfinite(total).item(),"Nonfinite training loss")
    q.require(all(p.grad is not None for p in model.parameters()),"Absent gradient")
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
    opt.step()
    return total.item(),norm.item()


def train_epoch(model,opt,train,graph,report):
    split_guard(train,"train")
    model.train()
    order = np.random.permutation(train.usable_indices)
    total = norm = 0.
    done = 0
    for ids in acc.groups(order):
        items = [train[int(i)] for i in ids]
        loss,grad = group_step(model,opt,items,train.stats,graph)
        total += loss*len(items)
        norm = max(norm,grad)
        done += len(items)
        if done%32==0 or done==len(order):
            report(done,len(order),norm)
    return total/done,norm


@torch.inference_mode()
def inner_loss(model,data,graph):
    split_guard(data,"inner_validation")
    model.eval()
    total = 0.
    for items in base.batches(data,data.usable_indices,2):
        x,persistence = acc.inputs(items,data.stats,graph[0].device)
        a,b = model(x,*graph,persistence)
        for i,item in enumerate(items):
            y = torch.as_tensor(labels(item,data.stats),device=x.device)
            valid = torch.as_tensor(item["valid_targets"],device=x.device)
            total += balanced_loss(a[i],b[i],y,valid,data.stats).item()
    q.require(math.isfinite(total),"Nonfinite validation loss")
    return total/len(data.usable_indices)


def fit(path,device,train,inner,graph,signature,cfg,notify):
    model,opt,scheduler = acc.setup(device)
    state = base.latest(path,signature)
    if state is None:
        state = dict(signature=signature,step=0,history=[],best_epoch=0,best_loss=math.inf)
    else:
        model.load_state_dict(state["weights"])
        opt.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        base.restore_random(state["random"],device)
        notify("restored",epoch=state["step"],previous_device=state["history"][-1]["device"])
    while state["step"]<cfg["epochs"] and state["step"]-state["best_epoch"]<cfg["neural"]["patience"]:
        if queue.STOP.exists():
            raise base.Pause
        epoch = state["step"]+1
        start = time.monotonic()
        def report(done,n,norm):
            notify("training",epoch=epoch,best=state["best_epoch"],windows=done,total=n,
                   max_grad_norm=norm,eta_s=round((time.monotonic()-start)*((cfg["epochs"]-epoch+1)*n-done)/done))
        lr = opt.param_groups[0]["lr"]
        tr,norm = train_epoch(model,opt,train,graph,report)
        va = inner_loss(model,inner,graph)
        scheduler.step(va)
        q.require(scheduler.last_epoch==epoch,"Scheduler drift")
        updates = epoch*math.ceil(len(train.usable_indices)/4)
        q.require(all(s["step"].item()==updates for s in opt.state.values()),"Optimizer drift")
        if va<state["best_loss"]:
            state.update(best_epoch=epoch,best_loss=va,best=copy.deepcopy(model.state_dict()))
        state["history"].append(dict(epoch=epoch,train_loss=tr,inner_loss=va,lr=lr,
                                    max_grad_norm=norm,optimizer_steps=updates,device=device,
                                    seconds=time.monotonic()-start,**gpu_stats(device)))
        state.update(step=epoch,weights=model.state_dict(),optimizer=opt.state_dict(),
                     scheduler=scheduler.state_dict(),random=base.random_state(device))
        base.commit_state(path,state)
        q.write(path/"history.json",state["history"])
        notify("epoch_saved",epoch=epoch,best=state["best_epoch"],inner_loss=va,
               eta_s=round(sum(h["seconds"] for h in state["history"])*(cfg["epochs"]-epoch)/epoch))
        if queue.STOP.exists():
            raise base.Pause
    return state["best"],state["best_epoch"],state["history"]


@torch.inference_mode()
def export(path,model,data,graph,split,notify):
    q.require(split in q.SPLITS and (path/"frozen.json").is_file(),"Freeze before export")
    split_guard(data,split)
    model.eval()
    out = path/split
    out.mkdir(exist_ok=True)
    n = len(data.usable_indices)
    def mapped(key,dtype):
        return np.lib.format.open_memmap(out/(key+".npy"),"w+",dtype,(n,len(data.nodes),8))
    pred,truth,valid = mapped("predictions","f4"),mapped("truth","f4"),mapped("valid","?")
    dates,daily,baseline = [],[],[]
    tick = time.monotonic()
    for items in base.batches(data,data.usable_indices,2):
        if queue.STOP.exists():
            raise base.Pause
        x,persistence = acc.inputs(items,data.stats,graph[0].device)
        a,b = (v.cpu().numpy() for v in model(x,*graph,persistence))
        last = np.stack([v["x"][-1,:,:8] for v in items])
        forecasts = physical(a,b,last[:,:,6],data.stats)
        for item,forecast,ref in zip(items,forecasts,last):
            i = len(dates)
            pred[i],truth[i],valid[i] = forecast,item["y"],item["valid_targets"]
            daily.append(errors(pred[i],truth[i],valid[i]))
            baseline.append(errors(ref,truth[i],valid[i])[0])
            dates.append(item["target_date"])
        if len(dates)%32==0 or len(dates)==n:
            notify("export_"+split,windows=len(dates),total=n,
                   eta_s=round((time.monotonic()-tick)*(n-len(dates))/len(dates)))
    for array in (pred,truth,valid):
        array.flush()
    np.save(out/"dates.npy",np.asarray(dates,dtype="datetime64[D]"))
    daily = np.asarray(daily)
    np.save(out/"daily_mae.npy",daily[:,0])
    np.save(out/"daily_mse.npy",daily[:,1])
    mae,mse = daily.mean(0)
    ref = np.mean(baseline,axis=0)
    scores = base.skill(mae,ref)
    q.write(out/"metrics.json",dict(days=n,mae=mae.tolist(),rmse=np.sqrt(mse).tolist(),
            valid_counts=valid.sum((0,1)).tolist(),persistence_mae=ref.tolist(),skill_pct=scores,
            aggregate_skill_pct=base.aggregate(scores),without_salinity_pct=base.aggregate(scores[:1]+scores[2:])))


def execute(path,fold,device,cfg,loader,reference):
    q.require(not (path/"complete.json").exists(),"Immutable completed run")
    started = time.monotonic()
    signature = queue.signature()
    identity = dict(signature=signature,model=queue.MODEL,fold=fold,plan=cfg)
    config = path/"config.json"
    if config.exists():
        q.require(q.read(config)==identity,"Run configuration changed")
    else:
        q.require(not (path/"frozen.json").exists(),"Missing configuration")
        q.write(config,identity)
    def notify(stage,**kwargs):
        q.progress(path,stage,device=device,elapsed_s=round(time.monotonic()-started,2),
                   **gpu_stats(device),**kwargs)
    if device=="cuda":
        torch.cuda.reset_peak_memory_stats()
    notify("start",cpu_fallback=device=="cpu",torch=str(torch.__version__),
           hardware=torch.cuda.get_device_name() if device=="cuda" else "CPU")
    def load(split):
        data = loader(fold,split,scaled=False)
        split_guard(data,split)
        count = cfg["counts"][fold][("train",*q.SPLITS).index(split)]
        q.require(len(data.usable_indices)==count and len(data.nodes)==cfg["nodes"],"Support mismatch")
        q.require(data.graph["edge_index"].shape==(2,cfg["edges"]),"Graph mismatch")
        q.require(data.stats["fold"]==fold and data.stats["wind"]=="B" and
                  data.stats["features_order"]==cfg["features"] and
                  data.stats["targets_order"]==cfg["targets"],"Wrong fold schema")
        return data
    train = load("train")
    inner = load("inner_validation")
    q.require(np.array_equal(train.nodes,inner.nodes),"Node order")
    np.save(path/"nodes.npy",train.nodes)
    q.require(q.sha(path/"nodes.npy")==reference["nodes.npy"],"Baseline site mismatch")
    graph = graph_for(train,device)
    frozen,best = path/"frozen.json",path/"best.pt"
    if not frozen.exists():
        weights,epoch,history = fit(path,device,train,inner,graph,signature+"-"+fold,cfg,notify)
        checkpoint(best,dict(weights=weights,signature=signature,selected_epoch=epoch,
                             model=queue.MODEL,fold=fold))
        q.write(path/"history.json",history)
        q.write(frozen,dict(selected_epoch=epoch,best_sha256=q.sha(best),
                            history_sha256=q.sha(path/"history.json"),device=device))
    record = q.read(frozen)
    q.require(q.sha(best)==record["best_sha256"] and
              q.sha(path/"history.json")==record["history_sha256"],"Corrupt frozen artifacts")
    saved = restore(best,signature)
    q.require((saved["model"],saved["fold"],saved["selected_epoch"])==
              (queue.MODEL,fold,record["selected_epoch"]),"Wrong best checkpoint")
    model = SmokeV3().to(device)
    model.load_state_dict(saved["weights"])
    for split in q.SPLITS:
        if queue.STOP.exists():
            raise base.Pause
        data = inner if split=="inner_validation" else load(split)
        q.require(np.array_equal(data.nodes,train.nodes),"Evaluation node order")
        export(path,model,data,graph,split,notify)
    proc = psutil.Process().memory_info()
    q.write(path/"runtime.json",dict(final_attempt_s=time.monotonic()-started,
            training_epoch_s=sum(r["seconds"] for r in q.read(path/"history.json")),
            peak_worker_bytes=getattr(proc,"peak_wset",proc.rss),**gpu_stats(device),
            device=device,torch=str(torch.__version__),python=sys.version))
    hashes = {k:q.sha(path/k) for k in sorted(q.required_files())}
    queue.aligned(hashes,reference)
    q.write(path/"complete.json",dict(signature=signature,fold=fold,model=queue.MODEL,
                                     selected_epoch=record["selected_epoch"],files=hashes))
    notify("complete",epoch=record["selected_epoch"],best=record["selected_epoch"],eta_s=0)


def main():
    action,device,*args = sys.argv[1:]
    cfg = queue.plan()
    q.require(device in ("cuda","cpu") and select_device(device)==device,"Unsupported device")
    seed_all(cfg["threads"])
    graph_probe(device)
    if device=="cuda":
        free,_ = torch.cuda.mem_get_info()
        q.require(free>=2626*2**20,"Free VRAM below measured reservation. Close GPU applications or use --cpu")
        print(torch.cuda.get_device_name(),free//2**20,"MiB free")
    if action=="check":
        model = SmokeV3()
        q.require(sum(p.numel() for p in model.parameters())==cfg["architecture"]["parameters"],
                  "Model size mismatch")
        print(sys.executable,torch.__version__,device)
        return
    fold, = args
    q.require(fold in q.FOLDS and action in ("run","resume"),"Invalid command")
    path = queue.BASE/fold
    ref = queue.references(cfg)[fold]
    q.disk_check(cfg,[(fold,queue.MODEL)])
    path.mkdir(exist_ok=action=="resume",parents=True)
    with q.lock(path/"worker.lock"),threadpool_limits(limits=cfg["threads"]):
        if (path/"complete.json").exists():
            queue.verify(path,fold,ref)
            return
        try:
            execute(path,fold,device,cfg,Phase5Dataset,ref)
        except (base.Pause,KeyboardInterrupt):
            q.progress(path,"paused")
            sys.exit(75)
        except Exception as exc:
            q.progress(path,"failed",error=str(exc)[:500],**gpu_stats(device))
            raise


if __name__=="__main__":
    main()
