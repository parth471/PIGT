"""Paired issue-day evaluation on the common Phase 8 origins. CPU environment."""
import os, json, hashlib, itertools, time
from pathlib import Path
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

ROOT=Path('results/phase8_multiday_forecasting')
B=Path('data/phase5/B')
C=json.loads((ROOT/'config.json').read_text())
H=C['horizons']
N=C['targets']
U=C['units']
F=['F1','F2','F3']


def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1048576),b''):
            h.update(b)
    return h.hexdigest()


def error(x,y):
    v=x.astype(float)-y
    v[...,6]=(v[...,6]+180)%360-180
    assert np.isfinite(v).all()
    return abs(v)


def blocks(n,k,rng,reps):
    # Moving, non-circular blocks with replacement, truncating the final block.
    start=rng.integers(0,n-k+1,(reps,(n+k-1)//k))
    ids=(start[:,:,None]+np.arange(k)).reshape(reps,-1)[:,:n]
    weights=np.zeros((reps,n))
    np.add.at(weights,(np.arange(reps)[:,None],ids),1/n)
    return weights


def skill(a):
    assert (a[...,:1,:]>0).all()
    z=100*(1-a/a[...,:1,:])
    return np.concatenate([z,z.mean(-1,keepdims=True),np.delete(z,1,-1).mean(-1,keepdims=True)],-1)


def daily(f,models,out):
    folder=ROOT/f
    issues=np.load(folder/'issues.npy')
    dates=np.load(folder/'dates.npy')
    np.testing.assert_array_equal(dates,issues[:,None]+H)
    assert np.load(folder/'valid.npy').all()
    ix=(dates-np.datetime64('2022-11-01')).astype(int)
    raw=np.load(B/'daily.npy','r')
    graph=np.load(B/f/'graph.npz')
    ids=graph['indices']
    cosine=np.cos(np.deg2rad(graph['static'][:,1]))
    a=np.empty((len(issues),4,len(models),4,8))
    flags=[]
    for j,m in enumerate(models):
        path=folder/(m+'.npy')
        meta=json.loads(path.with_suffix('.json').read_text())
        assert meta['sha256']==sha(path) and meta['fold']==f
        pred=np.load(path,'r')
        assert pred.shape==(len(issues),1 if m=='persistence' else 4,len(ids),8)
        for l,h in enumerate(H):
            x=pred[:,0 if m=='persistence' else l]
            flags.append([f,m,h,int((x[:,:,4]<0).sum()),int((x[:,:,5]<0).sum())])
            for i in range(0,len(issues),8):
                s=slice(i,i+8)
                y=raw[np.ix_(ix[s,l],ids)]
                v=error(x[s],y)
                a[s,l,j,0]=v.mean(1)
                a[s,l,j,1]=(v*v).mean(1)
                a[s,l,j,2]=np.sqrt(a[s,l,j,1])
                a[s,l,j,3]=np.average(v,axis=1,weights=cosine)
    np.save(out/(f+'_daily.npy'),a)
    return a,flags


def evaluate():
    tick=time.perf_counter()
    models=list(C['models'])
    for m in ['ridge_direct','stgcn_direct','pigt_v3_direct']:
        if all((ROOT/f/(m+'.json')).exists() for f in F):
            models.append(m)
    out=ROOT/('evaluation_'+str(len(models)))
    out.mkdir(exist_ok=True)
    flags=[]; days=[]
    for f in F:
        a,r=daily(f,models,out)
        days.append(a)
        flags.extend(r)
    pd.DataFrame(flags,columns='fold model lead negative_swh negative_wind'.split()).to_csv(out/'flags.csv',index=False)
    summary=[]; agg=[]; conf=[]
    arrays=[]
    for a in days:
        means=a.mean(0)
        mae,mse,root,cos=np.moveaxis(means,2,0)
        arrays.append((mae,np.sqrt(mse),root,cos,skill(mae),skill(np.sqrt(mse)),skill(cos)))
    macro=tuple(np.mean(g,axis=0) for g in zip(*arrays))
    for scope,(mae,rmse,root,cos,z,rs,cs) in zip(F+['macro'],arrays+[macro]):
        for i,h in enumerate(H):
            for j,m in enumerate(models):
                agg.append([scope,m,h,*z[i,j,-2:],*cs[i,j,-2:],*(z[i,j,-2:]-z[0,j,-2:])])
                for t,name in enumerate(N):
                    base=mae[0,j,t]
                    summary.append([scope,m,h,name,U[t],mae[i,j,t],rmse[i,j,t],root[i,j,t],cos[i,j,t],z[i,j,t],rs[i,j,t],
                                    mae[i,j,t]-base,100*(mae[i,j,t]/base-1)])
    cols='scope model lead target unit mae rmse mean_daily_rmse cosine_mae skill_pct rmse_skill_pct growth growth_pct'
    table=pd.DataFrame(summary,columns=cols.split())
    table.to_csv(out/'targets.csv',index=False)
    ag=pd.DataFrame(agg,columns='scope model lead all_pct without_pct cosine_all cosine_without change_pp change_without_pp'.split())
    ag.to_csv(out/'aggregate.csv',index=False)
    cfg=C['bootstrap']
    for k in cfg['blocks']:
        rng=np.random.default_rng(cfg['seed'])
        draws=0
        for a in days:
            w=blocks(len(a),k,rng,cfg['draws'])
            values=(w@a[:,:,:,0,:].reshape(len(a),-1)).reshape(len(w),4,len(models),8)
            draws=draws+skill(values)/3
        for l,h in enumerate(H):
            for ref,j in itertools.combinations(range(len(models)),2):
                delta=draws[:,l,j]-draws[:,l,ref]
                low,high=np.quantile(delta,[.025,.975],axis=0)
                for t,name in enumerate(N+['all','without_salinity']):
                    conf.append([k,h,models[j],models[ref],name,macro[4][l,j,t]-macro[4][l,ref,t],low[t],high[t]])
    pd.DataFrame(conf,columns='block lead model reference target delta_pp lower95 upper95'.split()).to_csv(out/'paired.csv',index=False)
    os.environ['MPLCONFIGDIR']=str((ROOT/'mpl').resolve())
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    if len(models)==7:
        from .phase8_figures import main_figures
        main_figures()
    for fields,data,file in [] if len(models)==7 else [(['all_pct','without_pct'],ag,'skill'),(N,table,'errors')]:
        fig,axes=plt.subplots(len(fields)//2,2,figsize=(12,3.25*len(fields)//2+1.5),squeeze=False)
        for ax,var in zip(axes.flat,fields):
            for m in models:
                rows=data[(data.scope=='macro')&(data.model==m)]
                vals=rows[var] if file=='skill' else rows[rows.target==var].mae
                ax.plot(H,vals,marker='o',label=m,linestyle='--' if 'direct' in m else '-')
            ax.set_xticks(H)
            ax.set_xlabel('Forecast lead (days)')
            ax.set_title((var.replace('_',' ')+'  MAE ('+U[N.index(var)]+')') if file=='errors' else
                         ('Eight targets' if var=='all_pct' else 'Excluding salinity'))
            if file=='skill':
                ax.set_ylabel('Skill vs persistence (%)')
            ax.grid(alpha=.2)
        fig.legend(*axes.flat[0].get_legend_handles_labels(),loc='lower center',ncol=3)
        fig.tight_layout(rect=(0,.85/fig.get_figheight(),1,1))
        fig.savefig(out/(file+'.png'),dpi=150)
        plt.close(fig)
    (out/'metadata.json').write_text(json.dumps(dict(models=models,seconds=time.perf_counter()-tick,
        daily_axes=['issue','lead','model','statistic','target'],statistics=['mae','mse','rmse','cosine_mae'],
        bootstrap=cfg,versions=[np.__version__,pd.__version__,matplotlib.__version__]),indent=2))
    print(ag.query("scope=='macro'").iloc[:,:5].to_string(index=False))


if __name__=='__main__':
    with threadpool_limits(2):
        evaluate()

