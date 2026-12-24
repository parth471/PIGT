"""Supplementary current metrics and physical-range audit. No corrections applied."""
import numpy as np
import pandas as pd
from . import phase8_evaluate as e


def run():
    raw=np.load(e.B/'daily.npy','r')
    for out in e.ROOT.glob('evaluation_*'):
        if (out/'diagnostics.csv').exists():
            continue
        import json
        records=[]
        for f in e.F:
            ids=np.load(e.B/f/'graph.npz')['indices']
            days=(np.load(e.ROOT/f/'dates.npy')-np.datetime64('2022-11-01')).astype(int)
            for model in json.loads((out/'metadata.json').read_text())['models']:
                pred=np.load(e.ROOT/f/(model+'.npy'),'r')
                for j,h in enumerate(e.H):
                    x=pred[:,0 if model=='persistence' else j]
                    u,v=[x[:,:,i].astype(float) for i in (2,3)]
                    a,b=[raw[days[:,j,None],ids[None,:],i].astype(float) for i in (2,3)]
                    actual=np.hypot(a,b)
                    speed=np.hypot(u,v)
                    error=abs(speed-actual)
                    valid=(actual>=.5)&(speed>0)
                    angles=abs(np.degrees(np.arctan2(v*a-u*b,u*a+v*b)))
                    daily=(angles*valid).sum(1)/valid.sum(1)
                    assert np.isfinite(daily).all()
                    records.append([f,model,h,error.mean(),np.sqrt((error**2).mean()),daily.mean(),
                        valid.sum(),(speed==0).sum(),speed.size,x[:,:,4].min(),x[:,:,5].min(),
                        (x[:,:,4]<0).sum(),(x[:,:,5]<0).sum(),(x[:,:,4]<0).any(1).sum(),
                        (x[:,:,5]<0).any(1).sum()])
        df=pd.DataFrame(records,columns=('fold model lead current_speed_mae current_speed_rmse '
             'current_direction_mae_deg direction_support zero_vectors node_days min_swh min_wind '
             'negative_swh negative_wind days_negative_swh days_negative_wind').split())
        df.to_csv(out/'diagnostics.csv',index=False)
        print(df.query("model=='pigt_v3' and lead==7").to_string(index=False))


if __name__=='__main__':
    run()

