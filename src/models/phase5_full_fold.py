"""One isolated Tier B baseline worker. Launch via phase5_baselines.cmd."""
import copy
import math
import os
import random
import sys
import time

import numpy as np
import psutil
import torch
from threadpoolctl import threadpool_limits

from . import phase5_queue as q
from .phase5_baselines import MODELS, encode, labels
from .phase5_dataset import Phase5Dataset
from .phase5_metrics import LINEAR, balanced_loss, errors, physical
from .phase5_train import checkpoint, restore, seed_all, select_device


class Pause(Exception):
    pass


def random_state(device):
    kind, keys, pos, gauss, cached = np.random.get_state()
    return dict(python=random.getstate(),numpy=(kind,keys.tolist(),pos,gauss,cached),
                torch=torch.get_rng_state(),cuda=torch.cuda.get_rng_state() if device=="cuda" else None)


def restore_random(state,device):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if device=="cuda" and state["cuda"] is not None:
        torch.cuda.set_rng_state(state["cuda"])


def commit_state(path,state):
    # Never invalidate the previous generation before publishing the new hash.
    file = path/f"state-{state['step']:04d}.pt"
    checkpoint(file,state)
    q.write(file.with_suffix(".json"),dict(sha256=q.sha(file),step=state["step"]))


def latest(path,signature):
    markers = sorted(path.glob("state-*.json"),reverse=True)
    for marker in markers:
        file = marker.with_suffix(".pt")
        try:
            meta = q.read(marker)
            if meta["sha256"]!=q.sha(file):
                continue
        except (ValueError,OSError,KeyError):
            continue
        record = restore(file,signature)
        q.require(record["step"]==meta["step"],"Wrong generation")
        return record
    q.require(not markers,"No valid checkpoint. Preserve directory for inspection")
    return None


class Ridge:
    """Augment the 98 predictors with a constant, penalize only predictors."""
    def __init__(self):
        self.xx = np.zeros((9,99,99),dtype=np.float64)
        self.xy = np.zeros((99,9),dtype=np.float64)

    def add(self,x,y,mask):
        x = np.column_stack([x,np.ones(len(x))])
        y = y.astype(np.float64)
        valid = mask[:,LINEAR+[6,6]]
        q.require(np.isfinite(x).all() and np.isfinite(y[valid]).all(),"Bad Ridge input")
        if valid.all():
            self.xx += x.T@x
            self.xy += x.T@y
        else:
            for j,m in enumerate(valid.T):
                a = x[m]
                self.xx[j] += a.T@a
                self.xy[:,j] += a.T@y[m,j]

    def solve(self):
        q.require((self.xx[:,-1,-1]>0).all(),"Missing Ridge label")
        reg = np.diag([1.]*98+[0.])
        w = np.column_stack([np.linalg.solve(self.xx[j]+reg,self.xy[:,j]) for j in range(9)])
        q.require(np.isfinite(w).all(),"Nonfinite Ridge solution")
        return torch.from_numpy(w)


def flat(x):
    return x.transpose(1,0,2).reshape(x.shape[1],98)


def batches(data,indices,size=4):
    for i in range(0,len(indices),size):
        yield [data[int(j)] for j in indices[i:i+size]]


def network(model,items,stats,edges):
    def stack(values):
        return torch.as_tensor(np.stack(values),device=edges.device)
    x,base = zip(*(encode(item,stats) for item in items))
    return model(stack(x),edges,None,None,stack(base))


def pass_loss(model,data,edges,optimizer=None,report=None):
    training = optimizer is not None
    expected = "train" if training else "inner_validation"
    q.require(all(r["split"]==expected for r in data.rows),"Split violation")
    model.train(training)
    indices = np.random.permutation(data.usable_indices) if training else data.usable_indices
    total = count = 0
    with torch.set_grad_enabled(training):
        for items in batches(data,indices):
            if training:
                optimizer.zero_grad(set_to_none=True)
            pred = network(model,items,data.stats,edges)
            y = torch.as_tensor(np.stack([labels(v,data.stats) for v in items]),device=edges.device)
            mask = torch.as_tensor(np.stack([v["valid_targets"] for v in items]),device=edges.device)
            loss = balanced_loss(*pred,y,mask,data.stats)
            q.require(torch.isfinite(loss).item(),"Nonfinite loss")
            if training:
                loss.backward()
                q.require(all(p.grad is not None for p in model.parameters()),"Absent gradient")
                torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
                optimizer.step()
            count += len(items)
            total += loss.item()*len(items)
            if report:
                report(count,len(indices))
    return total/count


def fit_neural(path,name,device,train,inner,edges,signature,cfg,notify):
    model = MODELS[name]().to(device)
    settings = cfg["neural"]
    opt = torch.optim.AdamW(model.parameters(),lr=settings["lr"],weight_decay=settings["weight_decay"])
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt,mode="min",**settings["plateau"])
    state = latest(path,signature)
    if state is None:
        state = dict(step=0,signature=signature,history=[],best_epoch=0,best_loss=math.inf)
    else:
        model.load_state_dict(state["weights"])
        opt.load_state_dict(state["optimizer"])
        sched.load_state_dict(state["scheduler"])
        restore_random(state["random"],device)
    while state["step"]<cfg["epochs"] and state["step"]-state["best_epoch"]<settings["patience"]:
        if q.STOP.exists():
            raise Pause
        epoch = state["step"]+1
        tick = time.monotonic()
        def report(done,n):
            if done%64==0 or done==n:
                notify("training",epoch=epoch,windows=done,total=n,
                       eta_s=round((time.monotonic()-tick)*((cfg["epochs"]-epoch+1)*n-done)/done))
        lr = opt.param_groups[0]["lr"]
        tr = pass_loss(model,train,edges,opt,report)
        va = pass_loss(model,inner,edges)
        sched.step(va)
        if va<state["best_loss"]:
            state.update(best_epoch=epoch,best_loss=va,best=copy.deepcopy(model.state_dict()))
        state["history"].append(dict(epoch=epoch,train_loss=tr,inner_loss=va,lr=lr,
                                     seconds=time.monotonic()-tick,device=device))
        state.update(step=epoch,weights=model.state_dict(),optimizer=opt.state_dict(),
                     scheduler=sched.state_dict(),random=random_state(device))
        commit_state(path,state)
        q.write(path/"history.json",state["history"])
        notify("epoch_saved",epoch=epoch,best=state["best_epoch"],inner_loss=va,
               eta_s=round(sum(x["seconds"] for x in state["history"])*(cfg["epochs"]-epoch)/epoch))
        if q.STOP.exists():
            raise Pause
    return state["best"],state["best_epoch"],state["history"]


def fit_ridge(path,train,signature,notify):
    q.require(all(r["split"]=="train" for r in train.rows),"Ridge split violation")
    ridge = Ridge()
    state = latest(path,signature)
    start = 0
    if state:
        start = state["step"]
        ridge.xx = state["xx"].numpy()
        ridge.xy = state["xy"].numpy()
    tick = time.monotonic()
    n = len(train.usable_indices)
    for i in range(start,n):
        item = train[int(train.usable_indices[i])]
        x,_ = encode(item,train.stats)
        ridge.add(flat(x),labels(item,train.stats),item["valid_targets"])
        done = i+1
        if done%32==0 or done==n or q.STOP.exists():
            commit_state(path,dict(signature=signature,step=done,xx=torch.from_numpy(ridge.xx),
                                   xy=torch.from_numpy(ridge.xy)))
            notify("ridge_saved",windows=done,total=n,
                   eta_s=round((time.monotonic()-tick)*(n-done)/(done-start)))
            if q.STOP.exists():
                raise Pause
    return ridge.solve(),None,[dict(windows=n,rows=ridge.xx[:,-1,-1].astype(int).tolist())]


def skill(mae,reference):
    return [float(100*(1-x/y)) if y>0 else None for x,y in zip(mae,reference)]


def aggregate(values):
    return float(np.mean(values)) if None not in values else None


@torch.inference_mode()
def evaluate(path,name,model,data,edges,split,notify):
    q.require(split in q.SPLITS and all(r["split"]==split for r in data.rows),"Wrong score split")
    q.require((path/"frozen.json").exists(),"Scoring before freeze")
    out = path/split
    out.mkdir(exist_ok=True)
    n = len(data.usable_indices)
    shape = (n,len(data.nodes),8)
    def mapped(key,dtype):
        return np.lib.format.open_memmap(out/(key+".npy"),"w+",dtype,shape)
    pred,truth,valid = mapped("predictions","f4"),mapped("truth","f4"),mapped("valid","?")
    daily,baseline,dates = [],[],[]
    tick = time.monotonic()
    if name in MODELS:
        model.eval()
    for items in batches(data,data.usable_indices,4 if name in MODELS else 1):
        if q.STOP.exists():
            raise Pause
        last = np.stack([v["x"][-1,:,:8] for v in items])
        if name=="persistence":
            forecasts = last
        else:
            if name=="ridge":
                x,_ = encode(items[0],data.stats)
                z = flat(x)@model[:-1].numpy()+model[-1].numpy()
                a,b = z[None,:,:7],z[None,:,7:]
            else:
                a,b = (v.cpu().numpy() for v in network(model,items,data.stats,edges))
            forecasts = physical(a,b,last[:,:,6],data.stats)
        for item,forecast,base in zip(items,forecasts,last):
            i = len(dates)
            pred[i],truth[i],valid[i] = forecast,item["y"],item["valid_targets"]
            daily.append(errors(pred[i],truth[i],valid[i]))
            baseline.append(errors(base,truth[i],valid[i])[0])
            dates.append(item["target_date"])
        if len(dates)%32==0 or len(dates)==n:
            notify("export_"+split,windows=len(dates),total=n,
                   eta_s=round((time.monotonic()-tick)*(n-len(dates))/len(dates)))
    for arr in (pred,truth,valid):
        arr.flush()
    np.save(out/"dates.npy",np.asarray(dates,dtype="datetime64[D]"))
    daily = np.asarray(daily)
    np.save(out/"daily_mae.npy",daily[:,0])
    np.save(out/"daily_mse.npy",daily[:,1])
    mae,mse = daily.mean(0)
    ref = np.mean(baseline,axis=0)
    scores = skill(mae,ref)
    q.write(out/"metrics.json",dict(days=n,mae=mae.tolist(),rmse=np.sqrt(mse).tolist(),
            valid_counts=valid.sum((0,1)).tolist(),persistence_mae=ref.tolist(),skill_pct=scores,
            aggregate_skill_pct=aggregate(scores),without_salinity_pct=aggregate(scores[:1]+scores[2:])))


def execute(path,fold,name,device,cfg,loader,signature):
    """An injected loader permits small, independent fixtures in regression tests."""
    q.require(not (path/"complete.json").exists(),"Completed run is immutable")
    tick = time.monotonic()
    config = path/"config.json"
    identity = dict(signature=signature,model=name,fold=fold,plan=cfg)
    if config.exists():
        q.require(q.read(config)==identity,"Existing run does not match current plan or source")
    else:
        q.require(not (path/"frozen.json").exists(),"Missing frozen configuration")
        q.write(config,identity)
    def notify(stage,**kwargs):
        q.progress(path,stage,elapsed_s=round(time.monotonic()-tick,2),device=device,**kwargs)
    notify("start",cpu_fallback=device!=cfg["devices"][name],torch=str(torch.__version__),
           hardware=torch.cuda.get_device_name() if device=="cuda" else "CPU")
    if device=="cuda":
        torch.cuda.reset_peak_memory_stats()
    def load(split):
        data = loader(fold,split,scaled=False)
        count = cfg["counts"][fold][("train",*q.SPLITS).index(split)]
        q.require(len(data.usable_indices)==count and len(data.nodes)==cfg["nodes"],"Support mismatch")
        q.require(data.graph["edge_index"].shape==(2,cfg["edges"]),"Graph mismatch")
        q.require(data.stats["wind"]=="B" and data.stats["fold"]==fold and
                  data.stats["features_order"]==cfg["features"] and
                  data.stats["targets_order"]==cfg["targets"],"Schema mismatch")
        return data
    train = load("train")
    inner = load("inner_validation")
    q.require(np.array_equal(train.nodes,inner.nodes),"Node order")
    edges = torch.as_tensor(train.graph["edge_index"],dtype=torch.long,device=device)
    frozen = path/"frozen.json"
    best = path/"best.pt"
    if not frozen.exists():
        if name in MODELS:
            weights,epoch,history = fit_neural(path,name,device,train,inner,edges,signature,cfg,notify)
        elif name=="ridge":
            weights,epoch,history = fit_ridge(path,train,signature,notify)
        else:
            q.require(name=="persistence","Unexpected model")
            weights,epoch,history = None,None,[]
        checkpoint(best,dict(weights=weights,signature=signature,selected_epoch=epoch,model=name,fold=fold))
        q.write(path/"history.json",history)
        q.write(frozen,dict(selected_epoch=epoch,best_sha256=q.sha(best),
                            history_sha256=q.sha(path/"history.json"),device=device))
    record = q.read(frozen)
    q.require(record["best_sha256"]==q.sha(best) and
              record["history_sha256"]==q.sha(path/"history.json"),"Corrupt frozen state")
    saved = restore(best,signature)
    q.require((saved["model"],saved["fold"])==(name,fold),"Checkpoint identity mismatch")
    model = saved["weights"]
    if name in MODELS:
        model = MODELS[name]().to(device)
        model.load_state_dict(saved["weights"])
    np.save(path/"nodes.npy",train.nodes)
    if q.STOP.exists():
        raise Pause
    evaluate(path,name,model,inner,edges,"inner_validation",notify)
    if q.STOP.exists():
        raise Pause
    outer = load("outer_evaluation")
    q.require(np.array_equal(train.nodes,outer.nodes),"Outer node order")
    evaluate(path,name,model,outer,edges,"outer_evaluation",notify)
    proc = psutil.Process().memory_info()
    q.write(path/"runtime.json",dict(final_attempt_s=time.monotonic()-tick,
            training_epoch_s=sum(r.get("seconds",0) for r in q.read(path/"history.json")),
            peak_worker_bytes=getattr(proc,"peak_wset",proc.rss),
            peak_allocated_bytes=torch.cuda.max_memory_allocated() if device=="cuda" else None,
            peak_reserved_bytes=torch.cuda.max_memory_reserved() if device=="cuda" else None,
            device=device,torch=str(torch.__version__),python=sys.version))
    hashes = {file:q.sha(path/file) for file in sorted(q.required_files())}
    q.write(path/"complete.json",dict(signature=signature,fold=fold,model=name,
                                     selected_epoch=record["selected_epoch"],files=hashes))
    notify("complete",epoch=record["selected_epoch"],eta_s=0)


def main():
    action,device,*args = sys.argv[1:]
    cfg = q.plan()
    q.require(device in ("cpu","cuda") and select_device(device)==device,"Invalid device")
    seed_all(cfg["threads"])
    if action=="check":
        print(sys.executable,torch.__version__,device,torch.cuda.get_device_name() if device=="cuda" else "")
        return
    fold,name = args
    q.require(action in ("run","resume") and device in ("cpu",cfg["devices"][name]),"Invalid command")
    path = q.folder(fold,name)
    q.disk_check(cfg,[(fold,name)])
    path.mkdir(exist_ok=action=="resume",parents=True)
    with q.lock(path/"worker.lock"),threadpool_limits(limits=cfg["threads"]):
        if (path/"complete.json").exists():
            q.verify(path,fold,name)
            return
        try:
            execute(path,fold,name,device,cfg,Phase5Dataset,q.signature())
        except (Pause,KeyboardInterrupt):
            q.progress(path,"paused")
            sys.exit(75)
        except Exception as exc:
            q.progress(path,"failed",error=str(exc)[:500])
            raise


if __name__=="__main__":
    main()
