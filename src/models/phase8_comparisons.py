"""Secondary diagnostics, independent numerical checks and matched contrasts."""
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from . import phase8_evaluate as e

O=e.ROOT
D=O/'evaluation_7'
families=['ridge','stgcn','pigt_v3']


def ranges(names,table):
    raw=np.load(e.B/'daily.npy','r')
    origins=pd.read_csv(O/'origins.csv')
    bounds=pd.read_csv('results/phase5_temporal_generalization/fold_boundaries.csv').set_index('fold')
    results=[]
    for f in e.F:
        train=origins[(origins.fold==f)&(origins.split=='train')]
        ids=np.load(e.B/f/'graph.npz')['indices']
        # Same training-only reference for the plausibility screen across strategies.
        a,b=[int((np.datetime64(bounds.loc[f,'train_'+k])-np.datetime64('2022-11-01')).astype(int)) for k in ['start','end']]
        lo=np.full(8,np.inf)
        hi=-lo
        for t in range(a,b+1,16):
            y=raw[t:min(b+1,t+16),ids,:]
            lo=np.minimum(lo,np.nanmin(y,axis=(0,1)))
            hi=np.maximum(hi,np.nanmax(y,axis=(0,1)))
        assert train['index'].max()+7==b
        dt=np.load(O/f/'dates.npy')
        idx=(dt-np.datetime64('2022-11-01')).astype(int)
        assert np.all(np.diff(idx[:,0])==1)
        daily=np.load(D/(f+'_daily.npy'))
        for j,m in enumerate(names):
            yhat=np.load(O/f/(m+'.npy'),'r')
            for l,h in enumerate(e.H):
                x=yhat[:,0 if m=='persistence' else l]
                assert x.shape==(len(dt),12225,8)
                ref=table.query('scope==@f and model==@m and lead==@h').set_index('target').loc[e.N]
                mae=[]; mse=[]
                for i in range(0,len(dt),12):
                    s=slice(i,i+12)
                    y=raw[np.ix_(idx[s,l],ids)]
                    delta=x[s].astype(float)-y
                    theta=np.radians(delta[:,:,6])
                    delta[:,:,6]=np.degrees(np.arctan2(np.sin(theta),np.cos(theta)))
                    mae.extend(abs(delta).mean(1))
                    mse.extend((delta**2).mean(1))
                np.testing.assert_allclose(mae,daily[:,l,j,0],atol=1e-10,rtol=1e-10)
                np.testing.assert_allclose(np.mean(mae,0),ref.mae,atol=1e-10,rtol=1e-10)
                np.testing.assert_allclose(np.sqrt(np.mean(mse,0)),ref.rmse,atol=1e-10,rtol=1e-10)
                for k,v in enumerate(e.N):
                    z=x[:,:,k]
                    bad=np.zeros(z.shape,bool)
                    if k in [1,4,5,7]:
                        bad=z<0
                    if k==6:
                        bad=(z<0)|(z>=360)
                    results.append([f,m,h,v,z.size,np.isnan(z).sum(),np.isinf(z).sum(),z.min(),z.max(),
                                    lo[k],hi[k],(z<lo[k]).sum(),(z>hi[k]).sum(),bad.sum(),bad.any(1).sum()])
    frame=pd.DataFrame(results,columns=('fold model lead target count nan_count inf_count min max '
          'train_min train_max below_train above_train invalid invalid_days').split())
    frame.to_csv(D/'physical_ranges.csv',index=False)
    flags=pd.read_csv(D/'flags.csv')
    for v,k in [('swh','negative_swh'),('wind_speed','negative_wind')]:
        np.testing.assert_array_equal(frame.query('target==@v').invalid,flags[k])


def contrasts(names):
    daily=[np.load(D/(f+'_daily.npy'))[:,:,:,0] for f in e.F]
    actual=np.mean([e.skill(z.mean(0)) for z in daily],axis=0)
    records=[]; primary=[]
    paired=pd.read_csv(D/'paired.csv')
    for block in [14,7,21]:
        rng=np.random.default_rng(42)
        draws=0
        draws_mae=0
        for a in daily:
            n=len(a)
            # Independent moving-block means via prefix sums instead of resampling weights.
            size=10000
            starts=rng.integers(n-block+1,size=(size,(n+block-1)//block))
            widths=np.minimum(block,n-np.arange(starts.shape[1])*block)
            sums=np.concatenate((np.zeros_like(a[:1]),np.cumsum(a,0)))
            avg=np.zeros((size,*a.shape[1:]))
            for j,width in enumerate(widths):
                avg+=sums[starts[:,j]+width]-sums[starts[:,j]]
            draws=draws+e.skill(avg/n)/3
            draws_mae=draws_mae+avg/n/3
        for l,h in enumerate(e.H):
            for i,m in enumerate(names):
                for j,ref in enumerate(names[:i]):
                    dist=draws[:,l,i]-draws[:,l,j]
                    obs=actual[l,i]-actual[l,j]
                    ci=np.quantile(dist,[.025,.975],axis=0)
                    subset=paired.query('block==@block and lead==@h and model==@m and reference==@ref')
                    assert subset.target.tolist()==e.N+['all','without_salinity']
                    np.testing.assert_allclose(subset[['delta_pp','lower95','upper95']],np.vstack([obs,ci]).T,atol=1e-9,rtol=1e-9)
                    if h==7 and block==14 and m=='pigt_v3_direct' and ref in ('pigt_v3','stgcn_direct','ridge_direct'):
                        for k,endpoint in [(-2,'all'),(-1,'without_salinity')]:
                            null=dist[:,k]-obs[k]
                            prob=(1+np.sum(abs(null)>=abs(obs[k])))/(len(null)+1)
                            primary.append([m,ref,endpoint,obs[k],ci[0,k],ci[1,k],prob])
                    if m!=ref+'_direct':
                        continue
                    gap=draws_mae[:,l,j]-draws_mae[:,l,i]
                    bounds=np.quantile(gap,[.025,.975],axis=0)
                    for k,v in enumerate(e.N):
                        base=np.mean([a[:,l,j,k].mean() for a in daily])
                        direct=np.mean([a[:,l,i,k].mean() for a in daily])
                        records.append([ref,h,v,block,base,direct,base-direct,*bounds[:,k],obs[k],*ci[:,k]])
    test=pd.DataFrame(primary,columns='model reference endpoint delta_pp lower95 upper95 centered_p'.split())
    assert len(test)==6
    test=test.sort_values('centered_p')
    test['holm_p']=np.minimum(1,np.maximum.accumulate(test.centered_p.to_numpy()*np.arange(6,0,-1)))
    test.to_csv(D/'primary_t7.csv',index=False)
    pd.DataFrame(records,columns=('family lead target block recursive_mae direct_mae mae_saved lower95_saved '
        'upper95_saved skill_gain_pp lower95_pp upper95_pp').split()).to_csv(D/'strategy_comparison.csv',index=False)


def run():
    names=e.json.loads((D/'metadata.json').read_text())['models']
    assert len(names)==7
    t=pd.read_csv(D/'targets.csv')
    agg=pd.read_csv(D/'aggregate.csv')
    ranks=[]
    for h in e.H:
        for v in e.N:
            g=t.query("scope=='macro' and lead==@h and target==@v")
            if h==1:
                g=g[~g.model.str.endswith('_direct')]
            for metric in ['mae','rmse']:
                s=g.sort_values(metric)
                ranks.append([h,v,metric,s.model.iloc[0],s[metric].iloc[0],s.model.iloc[1],s[metric].iloc[1]])
    pd.DataFrame(ranks,columns='lead target metric first value second runner_up'.split()).to_csv(D/'winners.csv',index=False)
    for (scope,h,m),g in t.groupby(['scope','lead','model']):
        row=agg.query('scope==@scope and model==@m and lead==@h').iloc[0]
        np.testing.assert_allclose([row.all_pct,row.without_pct],
            [g.skill_pct.mean(),g[g.target!='salinity'].skill_pct.mean()],atol=1e-10)
    ranges(names,t)
    contrasts(names)
    print('Verified 84 forecast sets and all paired confidence limits.')


if __name__=='__main__':
    with threadpool_limits(2):
        run()
