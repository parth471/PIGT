"""Optional telemetry, enabled only in the pilot process."""
import os
if os.environ.get('PIGT_PILOT_TIMING')=='1':
    import time, json, threading, subprocess, functools
    from pathlib import Path
    from src.models import phase8 as p
    root=Path(__file__).resolve().parents[1]
    def monitor():
        with (root/'gpu.csv').open('x') as f:
            print('unix,util_pct,memory_MiB,temp_C,power_W',file=f)
            while True:
                v=subprocess.check_output(['nvidia-smi','--query-gpu=utilization.gpu,memory.used,temperature.gpu,power.draw','--format=csv,noheader,nounits'],text=True).strip()
                print(time.time(),v,sep=',',file=f,flush=True)
                time.sleep(1)
    def watch(module,key,model):
        fn=getattr(module,key)
        @functools.wraps(fn)
        def timed(*a,**kw):
            train=key=='train_epoch' or (key=='pass_loss' and len(a)>3 and a[3] is not None)
            phase='train' if train else 'validation'
            p.torch.cuda.synchronize()
            t=time.time()
            value=fn(*a,**kw)
            p.torch.cuda.synchronize()
            stop=time.time()
            row=dict(model=model,phase=phase,start=t,end=stop,seconds=stop-t,
                     loss=value[0] if isinstance(value,tuple) else value,
                     max_grad=value[1] if isinstance(value,tuple) else None,
                     **p.pw.gpu_stats('cuda'))
            with (root/'timing.jsonl').open('a') as f:
                print(json.dumps(row),file=f)
            print(row,flush=True)
            return value
        setattr(module,key,timed)
    watch(p.ff,'pass_loss','stgcn')
    watch(p.pw,'train_epoch','pigt_v3')
    watch(p.pw,'inner_loss','pigt_v3')
    threading.Thread(target=monitor,daemon=True).start()
