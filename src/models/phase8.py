"""Retrospective B benchmark. Run as python -m src.models.phase8 from repo root."""
import json, time, shutil, platform, sys
from pathlib import Path
import numpy as np
import pandas as pd
import psutil
import torch
from threadpoolctl import threadpool_limits
from . import phase5_pigt_worker as pw, phase5_full_fold as ff
from .phase5_dataset import Phase5Dataset, START, calendar, history, digest, check
from .phase5_metrics import physical
from .phase5_train import seed_all, restore
from .phase4_data import TARGETS, UNITS

OUT = Path('results/phase8_multiday_forecasting')
P5 = Path('results/phase5_temporal_generalization')
FOLDS = ('F1','F2','F3')
H = (1,3,5,7)
MODELS = ('persistence','ridge','stgcn','pigt_v3')
DEVICE = 'cuda'
TOL = np.array([1e-5,1e-5,2e-6,2e-6,2e-6,1e-5,.002,.00013])


def read(p):
    return json.loads(p.read_text(encoding='utf-8-sig'))


def write(p, obj):
    tmp = p.with_suffix('.partial')
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False))
    tmp.replace(p)


def log(*args):
    print(*args, flush=True)
    with (OUT/'execution.log').open('a') as f:
        print(time.strftime('%Y-%m-%dT%H:%M:%S'), *args, file=f)


def source(f,m):
    root = Path('data/phase5')
    if m=='pigt_v3':
        return root/'pigt_v3/B/seed42'/f
    return root/'full_fold/B/seed42'/f/m


def origins(data):
    days = np.array([r['target_date'] for r in data.rows],dtype='datetime64[D]')
    check(np.all(np.diff(days)==np.timedelta64(1,'D')), 'calendar gap')
    return days[data.usable_indices[data.usable_indices < len(days)-6]]-1


def dataset(f, split):
    d = Phase5Dataset(f,split,scaled=False)
    t = origins(d)
    expected = {'train':[363,484,607],'inner_validation':[43]*3,'outer_evaluation':[115,117,116]}
    check(len(t)==expected[split][FOLDS.index(f)], 'origin support')
    check(d.stats['targets_order']==TARGETS and d.stats['features_order'][:8]==TARGETS,'schema')
    check(d.graph['edge_index'].shape==(2,97800) and len(d.nodes)==12225,'graph')
    np.testing.assert_array_equal(d.nodes,np.load('data/phase6/spatial/nodes.npy'))
    return d


def frames(d, days):
    items=[]
    for day in days:
        t=int((day-START).astype(int))+1
        dynamic,_=history(d.raw,d.ids,d.age,d.means,t)
        x=np.empty((7,len(d.nodes),13),dtype='f4')
        x[:,:,:8]=dynamic
        x[:,:,8:11]=d.graph['static']
        x[:,:,11:]=calendar(np.arange(t-7,t))[:,None,:]
        check(np.isfinite(x).all(),'unusable history')
        items.append(dict(x=x,nodes=d.nodes))
    return items


def advance(items, predictions, days):
    cal=calendar((days-START).astype(int))
    for item,y,cy in zip(items,predictions,cal):
        x=item['x']
        x[:-1,:,:8]=x[1:,:,:8].copy()
        x[-1,:,:8]=y
        x[:-1,:,11:]=x[1:,:,11:].copy()
        x[-1,:,11:]=cy


def load(d,m):
    p=source(d.fold,m)
    meta=read(p/'frozen.json')
    cfg=read(p/'config.json')
    c=cfg['plan']
    check(c['wind']=='B' and c['seed']==42 and c['history']==7 and c['horizon']==1 and
          c['features']==d.stats['features_order'] and c['targets']==TARGETS and c['units']==UNITS,'config')
    np.testing.assert_array_equal(d.nodes,np.load(p/'nodes.npy'))
    check(digest(p/'best.pt')==meta['best_sha256'] and digest(p/'history.json')==meta['history_sha256'],'hash')
    s=restore(p/'best.pt',cfg['signature'])
    check((s['model'],s['fold'],s['selected_epoch'])==(m,d.fold,meta['selected_epoch']),'identity')
    if m=='ridge':
        return s['weights'].numpy(),None
    if m=='persistence':
        return None,None
    model=pw.SmokeV3() if m=='pigt_v3' else ff.MODELS[m]()
    model.load_state_dict(s['weights'],strict=True)
    graph=pw.graph_for(d,DEVICE) if m=='pigt_v3' else torch.as_tensor(d.graph['edge_index'],device=DEVICE,dtype=torch.long)
    return model.to(DEVICE).eval(),graph


@torch.inference_mode()
def predict(m,model,graph,items,stats):
    last=np.stack([i['x'][-1,:,:8] for i in items])
    if m=='persistence':
        return last
    if m=='ridge':
        z=np.stack([ff.flat(ff.encode(v,stats)[0])@model[:-1]+model[-1] for v in items])
        a,b=z[:,:,:7],z[:,:,7:]
    else:
        if m=='pigt_v3':
            x,anchor=pw.acc.inputs(items,stats,DEVICE)
            pair=model(x,*graph,anchor)
        else:
            pair=ff.network(model,items,stats,graph)
        a,b=[v.cpu().numpy() for v in pair]
    pred=physical(a,b,last[:,:,6],stats).astype('f4')
    check(np.isfinite(pred).all(),'invalid prediction')
    return pred


def rollout(d,days,m,model,graph,steps=7):
    items=frames(d,days)
    for h in range(1,steps+1):
        y=predict(m,model,graph,items,d.stats)
        if h in H:
            yield h,y
        if h<steps:
            advance(items,y,days+h)


def run(d,m,folder):
    begin=time.perf_counter()
    record=folder/(m+'.json')
    file=folder/(m+'.npy')
    if record.exists():
        check(read(record)['sha256']==digest(file),'modified forecast')
        return
    torch.cuda.reset_peak_memory_stats()
    model,graph=load(d,m)
    p=source(d.fold,m)/'outer_evaluation'
    dates=np.load(p/'dates.npy')
    days=origins(d)
    np.testing.assert_array_equal(dates, np.arange(days[0]+1,days[-1]+8))
    ref=np.load(p/'predictions.npy','r')
    truth=np.load(p/'truth.npy','r')
    check(np.load(p/'valid.npy','r').all(),'incomplete reference')
    batch={'pigt_v3':2,'stgcn':4}.get(m,1)
    maxima=np.zeros(8)
    for i in range(0,len(dates),batch):
        dt=dates[i:i+batch]
        _,y=next(rollout(d,dt-1,m,model,graph,1))
        np.testing.assert_array_equal(truth[i:i+batch],d.raw[np.ix_((dt-START).astype(int),d.ids)])
        err=y.astype(float)-ref[i:i+batch]
        err[:,:,6]=(err[:,:,6]+180)%360-180
        maxima=np.maximum(maxima,abs(err).max((0,1)))
    log(d.fold,m,'replay',maxima.tolist())
    check((maxima<=TOL).all(),'replay discrepancy')
    shape=(len(days),1 if m=='persistence' else 4,len(d.nodes),8)
    tmp=file.with_suffix('.part')
    arr=np.lib.format.open_memmap(tmp,mode='w+',dtype='f4',shape=shape)
    for i in range(0,len(days),batch):
        for h,y in rollout(d,days[i:i+batch],m,model,graph,1 if m=='persistence' else 7):
            arr[i:i+batch,H.index(h)]=y
    arr.flush()
    del arr
    tmp.replace(file)
    meta=dict(model=m,fold=d.fold,shape=shape,origins=len(days),replay=len(dates),max_abs=maxima.tolist(),
              tolerance=TOL.tolist(),source=str(p.parent),sha256=digest(file),checkpoint=digest(p.parent/'best.pt'),
              reference=digest(p/'predictions.npy'),seconds=time.perf_counter()-begin,
              rss=psutil.Process().memory_info().rss,**pw.gpu_stats(DEVICE))
    write(record,meta)
    log(d.fold,m,'complete',round(meta['seconds'],2))


def prepare():
    rows=[]
    for f in FOLDS:
        folder=OUT/f
        folder.mkdir(exist_ok=True)
        end=None
        for split in ('train','inner_validation','outer_evaluation'):
            d=dataset(f,split)
            days=origins(d)
            if end is not None:
                check(days[0]+1>end,'split overlap')
            end=days[-1]+7
            for t in days:
                rows.append([f,split,t-6,t,int((t-START).astype(int)),*[t+h for h in H]])
        np.save(folder/'issues.npy',days)
        np.save(folder/'dates.npy',days[:,None]+np.array(H))
        for t in days:
            check(np.isfinite(d.raw[np.ix_(int((t-START).astype(int))+np.array(H),d.ids)]).all(),'missing labels')
        np.save(folder/'valid.npy',np.ones((1,1,len(d.nodes),8),dtype=bool))
        log(f,'origins verified',len(days))
    pd.DataFrame(rows,columns=['fold','split','start','issue','index','t1','t3','t5','t7']).to_csv(OUT/'origins.csv',index=False)


def main():
    seed_all(2)
    if not (OUT/'config.json').exists():
        write(OUT/'config.json',dict(commit='8c0ebc7',wind='B',seed=42,history=7,horizons=H,targets=TARGETS,
              units=UNITS,models=MODELS,tolerance=TOL.tolist(),python=sys.version,torch=torch.__version__,
              cuda=torch.version.cuda,gpu=str(torch.cuda.get_device_properties(0)),numpy=np.__version__,
              cpu=platform.processor(),cores=psutil.cpu_count(logical=False),ram=psutil.virtual_memory().total,
              free=shutil.disk_usage('.').free,bootstrap=dict(draws=10000,blocks=[14,7,21],seed=42)))
    prepare()
    for f in FOLDS:
        d=dataset(f,'outer_evaluation')
        for m in MODELS:
            run(d,m,OUT/f)


if __name__=='__main__':
    with threadpool_limits(2):
        main()
