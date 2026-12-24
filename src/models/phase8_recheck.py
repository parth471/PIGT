"""Read-only checkpoint, recovery and forecast replay checks. No optimizer steps."""
import time
import json
import math
import random
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits
from . import phase8_direct as direct
p=direct.p
O=p.OUT
D=O/'evaluation_7'


def validate_state(state, history):
    assert state['history']==history and state['epoch']==len(history)
    assert state['scheduler']['last_epoch']==len(history)
    assert state['best_loss']==min(t['inner'] for t in history)
    for weights in [state['weights'],state['best'],*state['optimizer']['state'].values()]:
        for x in weights.values():
            if torch.is_tensor(x):
                assert torch.isfinite(x).all()
    def draw():
        p.ff.restore_random(state['random'],'cuda')
        return [random.random(),np.random.random(),torch.rand(1).item(),torch.rand(1,device='cuda').item()]
    assert draw()==draw()


def job_record(job,events):
    m,f,h=job['model'],job['fold'],job['h']
    folder=O/'train'/f/m/str(h)
    r=p.read(folder/'complete.json')
    hist=r['history']
    assert r['mode']=='train' and 7<=len(hist)<=30
    assert all(z['epoch']==i+1 and math.isfinite(z['train']) and math.isfinite(z['inner']) for i,z in enumerate(hist))
    assert r['best']==min(hist,key=lambda z:z['inner'])['epoch']
    for i in range(1,len(hist)):
        assert i-min(hist[:i],key=lambda z:z['inner'])['epoch']<6
    assert len(hist)==30 or len(hist)-r['best']==6
    assert p.digest(folder/'best.pt')==r['sha256']
    best=p.restore(folder/'best.pt',r['signature'])
    assert best['job']==job and best['epoch']==r['best']
    assert p.read(O/f/(m+'_direct.json'))['checkpoints'][str(h)]==r['sha256']
    for i in [len(hist)-1,len(hist)]:
        path=folder/('resume'+str(i%2)+'.pt')
        meta=p.read(path.with_suffix('.json'))
        assert meta['epoch']==i and p.digest(path)==meta['sha256']
        validate_state(p.restore(path,r['signature']),hist[:i])
    last=direct.resume(folder,r['signature'])
    assert last['epoch']==len(hist)
    for k,x in best['weights'].items():
        assert torch.equal(x,last['best'][k])
    data=direct.Direct(p.dataset(f,'inner_validation'),h)
    model,graph=p.load(data.d,m)
    model.load_state_dict(last['weights'])
    opt=torch.optim.AdamW(model.parameters(),lr=.0015,weight_decay=.0001)
    sched=torch.optim.lr_scheduler.ReduceLROnPlateau(opt,**job['neural']['plateau'])
    opt.load_state_dict(last['optimizer'])
    sched.load_state_dict(last['scheduler'])
    assert sched.last_epoch==len(hist)
    n={'F1':363,'F2':484,'F3':607}[f]
    assert len(opt.state)==len(list(model.parameters()))
    assert all(int(a['step'])==math.ceil(n/4)*len(hist) for a in opt.state.values())
    model.load_state_dict(best['weights'])
    with torch.inference_mode():
        loss=p.pw.inner_loss(model,data,graph) if m=='pigt_v3' else p.ff.pass_loss(model,data,graph)
    assert abs(loss-last['best_loss'])<1e-7
    # Match each committed epoch to its telemetry, excluding any discarded partial attempts.
    ev=[t for t in events if t.get('model')==m and t.get('fold')==f and t.get('lead')==h]
    pairs=[(a,b) for a,b in zip(ev,ev[1:]) if a['kind']=='train' and b['kind']=='inner']
    used=[]
    for t in hist[::-1]:
        while pairs:
            a,b=pairs.pop()
            if a['loss']==t['train'] and b['loss']==t['inner']:
                used.append((a,b))
                break
        else:
            raise ValueError('missing telemetry')
    gpu=[x for x in events if x['kind']=='gpu' and any(a['start']<=x['unix']<=b['unix'] for a,b in used)]
    return dict(lead=h,fold=f,model=m,epochs=len(hist),best_epoch=r['best'],validation_loss=last['best_loss'],
                replay_abs=abs(loss-last['best_loss']),train_s=sum(a['seconds'] for a,b in used),
                validation_s=sum(b['seconds'] for a,b in used),epoch_s=sum(t['seconds'] for t in hist),
                allocated_MB=r['peak_allocated_bytes']/1e6,reserved_MB=r['peak_reserved_bytes']/1e6,
                mean_gpu_pct=np.mean([x['util'] for x in gpu]),peak_temp_C=max(x['celsius'] for x in gpu),
                path=(folder/'best.pt').as_posix(),sha256=r['sha256'])


def replay(d,m):
    f=d.fold
    days=p.origins(d)
    np.testing.assert_array_equal(days,np.load(O/f/'issues.npy'))
    ref=np.load(O/f/(m+'.npy'),'r')
    model,graph=p.load(d,m)
    batch={'pigt_v3':2,'stgcn':4}.get(m,1)
    stats=[]
    def measure(label,lead,fn):
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start=time.perf_counter()
        maxdiff=0.
        for i in range(0,len(days),batch):
            sl=slice(i,i+batch)
            for h,y in fn(days[sl]):
                z=ref[sl,0 if m=='persistence' else p.H.index(h)]
                maxdiff=max(maxdiff,float(abs(y-z).max()))
        torch.cuda.synchronize()
        assert maxdiff==0,(label,f,lead,maxdiff)
        stats.append([f,label,lead,len(days),time.perf_counter()-start,
                      torch.cuda.max_memory_allocated()/1e6 if m in ('stgcn','pigt_v3') else 0,maxdiff])
    measure(m,'all',lambda dates:p.rollout(d,dates,m,model,graph,1 if m=='persistence' else 7))
    if m=='persistence':
        return stats
    if m!='ridge':
        measure(m,'shared_T1',lambda dates:p.rollout(d,dates,m,model,graph,1))
    direct_ref=np.load(O/f/(m+'_direct.npy'),'r')
    np.testing.assert_array_equal(ref[:,0],direct_ref[:,0])
    ref=direct_ref
    if m=='ridge':
        coefs=np.hsplit(np.load(O/f/'ridge_coefficients.npy'),3)
    for j,h in enumerate(p.H[1:]):
        if m=='ridge':
            model=coefs[j]
        else:
            batch=2
            path=O/'train'/f/m/str(h)
            model.load_state_dict(p.restore(path/'best.pt',p.read(path/'complete.json')['signature'])['weights'])
        measure(m+'_direct',h,lambda dates:[(h,p.predict(m,model,graph,p.frames(d,dates),d.stats))])
    return stats


def ridge_cost():
    rows=[]
    for f in p.FOLDS:
        d=p.dataset(f,'outer_evaluation')
        m,g=p.load(d,'ridge')
        days=p.origins(d)
        ref=np.load(O/f/'ridge.npy','r')
        start=time.perf_counter()
        for i in range(len(days)):
            _,y=next(p.rollout(d,days[i:i+1],'ridge',m,g,1))
            assert np.array_equal(y[0],ref[i,0])
        rows.append([f,len(days),time.perf_counter()-start])
    pd.DataFrame(rows,columns=['fold','origins','seconds']).to_csv(D/'ridge_shared_t1.csv',index=False)


def run():
    p.seed_all(2)
    events=[json.loads(s) for s in (O/'training_events.jsonl').read_text().splitlines()]
    jobs=direct.plan()
    assert len(jobs)==18
    rows=[]
    for job in jobs:
        rows.append(job_record(job,events))
        print('validated',len(rows),flush=True)
    pd.DataFrame(rows).to_csv(O/'training_summary.csv',index=False)
    speed=[]
    for f in p.FOLDS:
        d=p.dataset(f,'outer_evaluation')
        for m in p.MODELS:
            speed.extend(replay(d,m))
            print('replayed',f,m,flush=True)
    pd.DataFrame(speed,columns='fold model lead origins seconds peak_allocated_MB max_abs'.split()).to_csv(D/'inference_cost.csv',index=False)


if __name__=='__main__':
    with threadpool_limits(2):
        run()
        ridge_cost()

