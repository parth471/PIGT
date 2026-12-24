"""Isolated direct-horizon experiments. No full fit without explicit --approved."""
import argparse, copy, hashlib, json, time, shutil
from pathlib import Path
import torch
import numpy as np
from threadpoolctl import threadpool_limits
from . import phase8 as p
from .phase5_train import checkpoint

QUEUE=p.OUT/'queue.json'


class Direct:
    def __init__(self,d,h,limit=None):
        self.d=d
        self.h=h
        self.days=p.origins(d)[:limit]
        self.stats=d.stats
        self.rows=[dict(split=d.rows[0]['split']) for _ in self.days]
        self.usable_indices=np.arange(len(self.days))

    def __getitem__(self,i):
        t=self.days[i]
        item=p.frames(self.d,[t])[0]
        y=self.d.raw[int((t-p.START).astype(int))+self.h,self.d.ids]
        mask=np.isfinite(y)
        p.check(mask.all(),'unexpected missing labels')
        item.update(y=y,valid_targets=mask)
        return item


def plan():
    jobs=[]
    for h in [7,3,5]:
        for f in p.FOLDS:
            for m in ['stgcn','pigt_v3']:
                root=p.source(f,m)
                cfg=p.read(root/'config.json')['plan']
                jobs.append(dict(fold=f,model=m,h=h,epochs=cfg['epochs'],neural=cfg['neural'],
                    seed=42,initialization=str(root/'best.pt'),sha256=p.digest(root/'best.pt'),
                    microbatch=2 if m=='pigt_v3' else 4,offset='last input',wind='B',
                    scaler=p.digest(p.Path('data/phase5/B')/f/'scaler.json')))
    if QUEUE.exists():
        p.check(jobs==p.read(QUEUE),'queue configuration drift')
    else:
        p.write(QUEUE,jobs)
    return jobs


def save(path,state):
    # Alternate generations. A partial newest write leaves the prior epoch usable.
    file=path/('resume'+str(state['epoch']%2)+'.pt')
    checkpoint(file,state)
    p.write(file.with_suffix('.json'),dict(epoch=state['epoch'],sha256=p.digest(file)))


def resume(path,sig):
    good=[]
    for meta in path.glob('resume*.json'):
        file=meta.with_suffix('.pt')
        r=p.read(meta)
        if file.exists() and p.digest(file)==r['sha256']:
            good.append((r['epoch'],file))
    p.check(good or not list(path.glob('resume*.json')),'corrupt recovery states')
    return p.restore(max(good)[1],sig) if good else None


def fit(job,mode):
    f,m,h=job['fold'],job['model'],job['h']
    p.seed_all(2)
    torch.cuda.reset_peak_memory_stats()
    settings=job['neural']
    small=mode=='smoke'
    limit=4 if small else None
    epochs=1 if mode!='train' else job['epochs']
    path=p.OUT/mode/f/m/str(h)
    path.mkdir(exist_ok=True,parents=True)
    deps=[Path(__file__),Path(p.__file__),p.P5/'preprocessing_manifest.json',p.OUT/'origins.csv',
          Path(p.ff.__file__),Path(p.pw.__file__),Path(p.pw.acc.__file__)]
    sig=hashlib.sha256(json.dumps([job,mode,[p.digest(x) for x in deps]],sort_keys=True).encode()).hexdigest()
    done=path/'complete.json'
    if done.exists():
        rec=p.read(done)
        p.check(rec['signature']==sig and rec['sha256']==p.digest(path/'best.pt'),'invalid finished run')
        return
    train=Direct(p.dataset(f,'train'),h,limit)
    val=Direct(p.dataset(f,'inner_validation'),h,2 if small else None)
    model,graph=p.load(train.d,m)
    opt=torch.optim.AdamW(model.parameters(),lr=settings['lr'],weight_decay=settings['weight_decay'])
    sched=torch.optim.lr_scheduler.ReduceLROnPlateau(opt,**settings['plateau'])
    state=resume(path,sig)
    if state:
        model.load_state_dict(state['weights'])
        opt.load_state_dict(state['optimizer'])
        sched.load_state_dict(state['scheduler'])
        p.ff.restore_random(state['random'],p.DEVICE)
    else:
        state=dict(signature=sig,epoch=0,best_epoch=0,best_loss=float('inf'),history=[])
    while state['epoch']<epochs and state['epoch']-state['best_epoch']<settings['patience']:
        tick=time.perf_counter()
        if m=='pigt_v3':
            loss,_=p.pw.train_epoch(model,opt,train,graph,lambda *args:None)
            v=p.pw.inner_loss(model,val,graph)
        else:
            loss=p.ff.pass_loss(model,train,graph,opt)
            v=p.ff.pass_loss(model,val,graph)
        sched.step(v)
        state['epoch']+=1
        if v<state['best_loss']:
            state.update(best_loss=v,best_epoch=state['epoch'],best=copy.deepcopy(model.state_dict()))
        state['history'].append(dict(epoch=state['epoch'],train=loss,inner=v,seconds=time.perf_counter()-tick))
        state.update(weights=model.state_dict(),optimizer=opt.state_dict(),scheduler=sched.state_dict(),
                     random=p.ff.random_state(p.DEVICE))
        save(path,state)
        p.log(mode,f,m,h,state['history'][-1])
        if (p.OUT/'PAUSE').exists():
            raise SystemExit('Paused at epoch boundary')
    if small:
        restored=resume(path,sig)
        model.load_state_dict(restored['weights'])
        opt.load_state_dict(restored['optimizer'])
        sched.load_state_dict(restored['scheduler'])
        p.ff.restore_random(restored['random'],p.DEVICE)
        model.eval()
        x=[val[0]]
        first=p.predict(m,model,graph,x,val.stats)
        model.load_state_dict(state['weights'])
        np.testing.assert_array_equal(first,p.predict(m,model,graph,x,val.stats))
    checkpoint(path/'best.pt',dict(weights=state['best'],signature=sig,job=job,epoch=state['best_epoch']))
    p.write(done,dict(signature=sig,sha256=p.digest(path/'best.pt'),history=state['history'],
                      best=state['best_epoch'],mode=mode,**p.pw.gpu_stats(p.DEVICE)))


def export(f,m,jobs):
    folder=p.OUT/f
    dest=folder/(m+'_direct.npy')
    if dest.with_suffix('.json').exists():
        p.check(p.read(dest.with_suffix('.json'))['sha256']==p.digest(dest),'direct forecast drift')
        return
    d=p.dataset(f,'outer_evaluation')
    days=p.origins(d)
    model,graph=p.load(d,m)
    src=folder/(m+'.npy')
    p.check(p.digest(src)==p.read(src.with_suffix('.json'))['sha256'],'recursive source')
    ref=np.load(src,'r')
    tmp=dest.with_suffix('.part')
    a=np.lib.format.open_memmap(tmp,mode='w+',dtype='f4',shape=ref.shape)
    a[:,0]=ref[:,0]
    hashes={}
    for j,h in enumerate(p.H[1:],1):
        path=p.OUT/'train'/f/m/str(h)
        meta=p.read(path/'complete.json')
        hashes[h]=p.digest(path/'best.pt')
        p.check(hashes[h]==meta['sha256'],'direct checkpoint')
        best=p.restore(path/'best.pt',meta['signature'])
        p.check(best['job'] in jobs and (best['job']['model'],best['job']['fold'],best['job']['h'])==(m,f,h),'job')
        model.load_state_dict(best['weights'])
        for i in range(0,len(days),2):
            a[i:i+2,j]=p.predict(m,model,graph,p.frames(d,days[i:i+2]),d.stats)
    a.flush()
    del a
    tmp.replace(dest)
    p.write(dest.with_suffix('.json'),dict(fold=f,model=m+'_direct',sha256=p.digest(dest),
            origins=len(days),checkpoints=hashes,t1=str(src)))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('mode',choices=['plan','smoke','pilot','train'])
    parser.add_argument('--approved',action='store_true')
    args=parser.parse_args()
    jobs=plan()
    if args.mode=='plan':
        return
    if args.mode in ('pilot','train'):
        p.check(args.approved,'training approval required')
        for j in jobs[:2]:
            path=p.OUT/'smoke'/j['fold']/j['model']/'7'
            p.check(p.read(path/'complete.json')['sha256']==p.digest(path/'best.pt'),'smoke')
        p.check(shutil.disk_usage('.').free>2500000000,'reserve 2.5 GB before training')
    for job in (jobs if args.mode=='train' else jobs[:2]):
        if (p.OUT/'PAUSE').exists():
            raise SystemExit('Paused')
        fit(job,args.mode)
    if args.mode=='train':
        for f in p.FOLDS:
            for m in ['stgcn','pigt_v3']:
                export(f,m,jobs)


if __name__=='__main__':
    with threadpool_limits(2):
        main()
