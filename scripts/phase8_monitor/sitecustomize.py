"""Opt-in GPU telemetry and checkpoint checks for the unchanged training worker."""
import os
if os.getenv('PIGT_TRAIN_MONITOR')=='1':
    import time, threading, subprocess, shutil, json, math, functools, atexit
    from src.models import phase8 as p
    root=p.OUT
    def event(**kw):
        with (root/'training_events.jsonl').open('a') as f:
            print(json.dumps(dict(unix=time.time(),**kw),allow_nan=False),file=f)
    def monitor():
        while True:
            free=shutil.disk_usage('.').free
            try:
                stats=subprocess.check_output(['nvidia-smi','--query-gpu=utilization.gpu,memory.used,temperature.gpu,power.draw','--format=csv,noheader,nounits'],timeout=8,text=True)
                util,mem,temp,power=map(float,stats.strip().split(','))
                event(kind='gpu',free=free,util=util,mib=mem,celsius=temp,watts=power)
                if free<1300000000 or temp>=90:
                    (root/'PAUSE').touch()
                    return
            except Exception as exc:
                event(kind='monitor_error',message=str(exc))
                (root/'PAUSE').touch()
                return
            time.sleep(15)
    def instrument(module,name,model):
        fn=getattr(module,name)
        @functools.wraps(fn)
        def timed(*args,**kwargs):
            train=name=='train_epoch' or (name=='pass_loss' and len(args)>3 and args[3] is not None)
            d=args[2 if name=='train_epoch' else 1]
            p.torch.cuda.synchronize()
            start=time.time()
            result=fn(*args,**kwargs)
            p.torch.cuda.synchronize()
            event(kind='train' if train else 'inner',fold=d.d.fold,model=model,lead=d.h,start=start,
                  seconds=time.time()-start,loss=result[0] if isinstance(result,tuple) else result,
                  grad=result[1] if isinstance(result,tuple) else None)
            return result
        setattr(module,name,timed)
    original=p.write
    def checked(path,obj):
        if path.name=='complete.json' and 'train' in path.parts:
            folder=path.parent
            sig=obj['signature']
            best=p.restore(folder/'best.pt',sig)
            hist=obj['history']
            assert all(math.isfinite(r[k]) for r in hist for k in ['train','inner'])
            assert best['epoch']==obj['best']==min(hist,key=lambda r:r['inner'])['epoch']
            assert p.digest(folder/'best.pt')==obj['sha256']
            last=folder/('resume'+str(len(hist)%2)+'.pt')
            assert p.digest(last)==p.read(last.with_suffix('.json'))['sha256']
            state=p.restore(last,sig)
            assert state['history']==hist and state['epoch']==len(hist)
            for k,v in best['weights'].items():
                assert p.torch.isfinite(v).all() and p.torch.equal(v,state['best'][k])
            event(kind='verified',path=str(folder),epochs=len(hist),best=obj['best'])
        original(path,obj)
    p.write=checked
    instrument(p.ff,'pass_loss','stgcn')
    instrument(p.pw,'train_epoch','pigt_v3')
    instrument(p.pw,'inner_loss','pigt_v3')
    event(kind='start')
    atexit.register(event,kind='exit')
    threading.Thread(target=monitor,daemon=True).start()
