"""Run from repository root with python -m results.phase8_multiday_forecasting.pilot.check_pilot."""
import random, math, json, shutil
from pathlib import Path
import numpy as np
import torch
import pandas as pd
from src.models import phase8_direct as direct
p=direct.p
root=p.OUT/'pilot'


def finite(value):
    if isinstance(value,torch.Tensor):
        assert torch.isfinite(value).all()
    elif isinstance(value,dict):
        for v in value.values():
            finite(v)
    elif isinstance(value,(tuple,list)):
        for v in value:
            finite(v)
    elif isinstance(value,float):
        assert math.isfinite(value)


def probe(r):
    p.ff.restore_random(r,'cuda')
    return [random.random(),np.random.permutation(363),torch.rand(8).numpy(),torch.rand(8,device='cuda').cpu().numpy()]


def check(job):
    p.seed_all(2)
    m=job['model']
    folder=root/'F1'/m/'7'
    rec=p.read(folder/'complete.json')
    sig=rec['signature']
    assert p.digest(folder/'best.pt')==rec['sha256']
    best=p.restore(folder/'best.pt',sig)
    s=direct.resume(folder,sig)
    assert best['job']==job and s['epoch']==best['epoch']==s['best_epoch']==1
    assert s['history']==rec['history'] and len(s['history'])==1
    assert s['scheduler']['mode_worse']==math.inf and s['scheduler']['mode']=='min'
    finite({**s,'scheduler':{k:v for k,v in s['scheduler'].items() if k!='mode_worse'}})
    finite(best)
    val=direct.Direct(p.dataset('F1','inner_validation'),7)
    net,graph=p.load(val.d,m)
    net.load_state_dict(s['weights'])
    opt=torch.optim.AdamW(net.parameters(),lr=.0015,weight_decay=.0001)
    sched=torch.optim.lr_scheduler.ReduceLROnPlateau(opt,**job['neural']['plateau'])
    opt.load_state_dict(s['optimizer'])
    sched.load_state_dict(s['scheduler'])
    assert sched.last_epoch==1 and sched.best==s['best_loss']
    assert len(opt.state)==len(list(net.parameters()))
    for key,entry in s['optimizer']['state'].items():
        assert int(entry['step'])==91
        for k,x in entry.items():
            assert torch.equal(x,opt.state_dict()['state'][key][k].cpu())
    for a,b in zip(probe(s['random']),probe(s['random'])):
        np.testing.assert_array_equal(a,b)
    for k,v in best['weights'].items():
        assert torch.equal(v,s['weights'][k])
    with torch.inference_mode():
        loss=p.pw.inner_loss(net,val,graph) if m=='pigt_v3' else p.ff.pass_loss(net,val,graph)
    assert abs(loss-s['best_loss'])<1e-7
    batch=2 if m=='pigt_v3' else 4
    def decode():
        net.eval()
        return np.concatenate([p.predict(m,net,graph,items,val.stats) for items in p.ff.batches(val,val.usable_indices,batch)])
    y=decode()
    net.load_state_dict(best['weights'])
    np.testing.assert_array_equal(y,decode())
    assert y.shape==(43,12225,8) and np.isfinite(y).all()
    metrics={}
    for k,name in enumerate(p.TARGETS):
        x=y[:,:,k]
        metrics[name]=dict(min=float(x.min()),max=float(x.max()),negative=int((x<0).sum()),negative_days=int((x<0).any(1).sum()))
    assert y[:,:,6].min()>=0 and y[:,:,6].max()<=360
    result=dict(replayed_loss=loss,loss_delta=abs(loss-s['best_loss']),finite_except_scheduler_sentinel=True,optimizer_steps=91,
                identical_decodes=True,rng_repeated=True,validation_node_days=43*12225,ranges=metrics,
                best_bytes=(folder/'best.pt').stat().st_size,resume_bytes=(folder/'resume1.pt').stat().st_size)
    print(m,result,flush=True)
    return result


if __name__=='__main__':
    jobs=direct.plan()[:2]
    out={j['model']:check(j) for j in jobs}
    gpu=pd.read_csv(root/'gpu.csv')
    for row in (root/'timing.jsonl').read_text().splitlines():
        r=json.loads(row)
        g=gpu[(gpu.unix>=r['start'])&(gpu.unix<=r['end'])]
        n=363 if r['phase']=='train' else 43
        r.update(samples=n,per_sample=r['seconds']/n,gpu_samples=len(g))
        if len(g):
            r.update(util_mean=float(g.util_pct.mean()),util_peak=int(g.util_pct.max()),peak_temp=int(g.temp_C.max()))
        out[r['model']][r['phase']]=r
    for m,z in out.items():
        seconds=[n*z['train']['per_sample']+z['validation']['seconds'] for n in [363,484,607]]
        z['fold_epoch_seconds']=seconds
        z['hours']={str(n):sum(seconds)*3*n/3600 for n in [7,15,20,25,30]}
    out['disk_free']=shutil.disk_usage('.').free
    p.write(root/'verification.json',out)

