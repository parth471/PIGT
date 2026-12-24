"""Offline research fixture for the seven matched strategies. No training or service."""
import argparse
from types import SimpleNamespace
import numpy as np
import torch
from threadpoolctl import threadpool_limits
from . import phase8 as p

D=p.OUT/'evaluation_7'
SAMPLE=p.OUT/'sample.npz'


def example(device,record=False):
    p.DEVICE=device
    p.seed_all(2)
    sample=np.load(SAMPLE)
    dates=sample['issues']
    grid=p.Path('data/phase5/B/F1')
    graph=dict(np.load(grid/'graph.npz'))
    np.testing.assert_array_equal(graph['nodes'],sample['nodes'])
    np.testing.assert_array_equal(dates[:,None]+p.H,sample['valid_dates'])
    d=SimpleNamespace(fold='F1',nodes=graph['nodes'],graph=graph,stats=p.read(grid/'scaler.json'))
    def fresh():
        return [dict(x=x.copy(),nodes=d.nodes) for x in sample['x']]
    rows=[]
    failed=[]
    def compare(name,h,y):
        if name=='pigt_v3' or (h==1 and name=='pigt_v3_direct'):
            z=sample['expected'][:,p.H.index(h)]
        else:
            key=name.removesuffix('_direct') if h==1 else name
            z=extra[key] if name=='persistence' else extra[key][:,p.H.index(h)-(1 if key.endswith('_direct') else 0)]
        err=y.astype(float)-z
        err[:,:,6]=(err[:,:,6]+180)%360-180
        mx=abs(err).max((0,1))
        count=(abs(err)>p.TOL).sum((0,1))
        if count.any():
            failed.append((name,h))
        rows.append(dict(model=name,h=h,max_abs=mx.tolist(),over=count.tolist()))
    if record:
        extra={}
        for name in p.read(D/'metadata.json')['models']:
            if name=='pigt_v3':
                continue
            x=np.load(p.OUT/'F1'/(name+'.npy'),'r')[:2]
            extra[name]=x[:,0] if name=='persistence' else x[:,1:] if name.endswith('_direct') else x
        if (D/'expected.npz').exists():
            with np.load(D/'expected.npz') as stored:
                for name,y in extra.items():
                    np.testing.assert_array_equal(y,stored[name])
        else:
            with (D/'expected.npz').open('xb') as f:
                np.savez_compressed(f,**extra)
    extra=np.load(D/'expected.npz')
    for m in p.MODELS:
        model,g=p.load(d,m)
        items=fresh()
        for h in range(1,8):
            y=p.predict(m,model,g,items,d.stats)
            if h in p.H:
                compare(m,h,y)
                if h==1 and m!='persistence':
                    compare(m+'_direct',h,y)
            if h<7:
                p.advance(items,y,dates+h)
        if m=='persistence':
            continue
        for j,h in enumerate(p.H[1:]):
            if m=='ridge':
                model=np.hsplit(np.load(p.OUT/'F1/ridge_coefficients.npy'),3)[j]
            else:
                folder=p.OUT/'train/F1'/m/str(h)
                r=p.read(folder/'complete.json')
                assert p.digest(folder/'best.pt')==r['sha256']
                state=p.restore(folder/'best.pt',r['signature'])
                assert state['job']['h']==h and state['job']['model']==m
                model.load_state_dict(state['weights'])
            compare(m+'_direct',h,p.predict(m,model,g,fresh(),d.stats))
    print(device,'cases',len(rows),'outside original tolerance',failed)
    return rows,failed


@torch.inference_mode()
def trace():
    """Localize first-step differences on identical physical inputs across devices."""
    import src.models.pigt_v2 as arch
    d=p.dataset('F1','outer_evaluation')
    x=np.load(SAMPLE)['x']
    items=[dict(x=v,nodes=d.nodes) for v in x]
    def run(device):
        p.DEVICE=device
        net,g=p.load(d,'pigt_v3')
        stages={}
        def capture(name):
            def record(mod,inputs,out):
                stages[name]=out.detach().cpu().numpy()
            return record
        for name in ['input_proj','temporal_transformer','temporal_norm','spatial_fuse',
                     'edge_block1','edge_block2','direction_head']:
            getattr(net,name).register_forward_hook(capture(name))
        a,b=p.pw.acc.inputs(items,d.stats,device)
        stages['encoded']=a.cpu().numpy()
        stages['gradient']=arch.compute_spatial_gradients(a[:,-1],g[0],g[2]).cpu().numpy()
        stages['decoded']=p.predict('pigt_v3',net,g,items,d.stats)
        return stages
    cpu=run('cpu')
    def diff(other):
        return {k:float(abs(v-other[k]).max()) for k,v in cpu.items()}
    return dict(cpu_repeat=diff(run('cpu')),cpu_cuda=diff(run('cuda')))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--device',choices=['cuda','cpu'],default='cuda')
    parser.add_argument('--create',action='store_true')
    args=parser.parse_args()
    with threadpool_limits(2):
        rows,bad=example(args.device,args.create)
        if args.create:
            assert args.device=='cuda'
            cpu,errors=example('cpu')
            p.write(D/'portability.json',dict(cuda=rows,cpu=cpu,trace=trace(),
                    original_tolerance=p.TOL.tolist(),failed_cpu=errors,failed_cuda=bad))
        if bad:
            raise SystemExit(1)

