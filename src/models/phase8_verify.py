"""Reconcile all-day T+1, validate common support and build a transfer inventory."""
import json, shutil
from pathlib import Path
import pandas as pd
import numpy as np
from . import phase8_evaluate as e

O=e.ROOT
P=Path('results/phase5_temporal_generalization')
S=Path('results/phase6_spatial_extremes/scientific_artifact_inventory.json')


def verify():
    models=e.C['models']
    files=set([S,P/'temporal_model_metrics.csv',P/'temporal_aggregate_skill.csv',
        P/'preprocessing_manifest.json',Path('data/phase6/spatial/weights.npy'),Path('data/phase6/spatial/nodes.npy')])
    prep=json.loads((P/'preprocessing_manifest.json').read_text())
    files.update(e.B/k for k in prep['files'])
    files.update(P/k for k in prep['protocol'])
    ref=pd.read_csv(P/'temporal_model_metrics.csv')
    summary=pd.read_csv(P/'temporal_aggregate_skill.csv')
    checks=[]
    for run in json.loads(S.read_text())['experiments']:
        f,m=run['fold'],run['model']
        if m not in models:
            continue
        folder=Path(run['path'])
        for name,r in run['files'].items():
            if not name.startswith('inner_validation'):
                file=folder/name
                assert e.sha(file)==r['sha256'],file
                files.add(file)
        meta=json.loads((O/f/(m+'.json')).read_text())
        assert np.all(np.array(meta['max_abs'])<=meta['tolerance'])
        outer=folder/'outer_evaluation'
        days=np.load(outer/'dates.npy')
        np.testing.assert_array_equal(np.load(O/f/'issues.npy')+1,days[:-6])
        y=np.load(outer/'truth.npy','r')
        pred=np.load(outer/'predictions.npy','r')
        now=np.load(O/f/(m+'.npy'),'r')
        a=[]
        for i in range(0,len(days),8):
            s=slice(i,i+8)
            v=e.error(pred[s],y[s])
            a.extend(v.mean(1))
        mae=np.mean(a,0)
        saved=ref.query('scope==@f and model==@m').set_index('target').loc[e.N].mae.to_numpy()
        np.testing.assert_allclose(mae,saved,rtol=1e-10,atol=1e-10)
        baseline=ref.query("scope==@f and model=='persistence'").set_index('target').loc[e.N].mae.to_numpy()
        scores=e.skill(np.stack([baseline,mae]))[1,-2:]
        np.testing.assert_allclose(scores,summary.query('scope==@f and model==@m')[['all_pct','without_pct']].values[0],atol=1e-9)
        diff=max(e.error(now[i,0],pred[i]).max() for i in range(len(now)))
        assert diff<=max(e.C['tolerance'])
        checks.append([f,m,len(days),len(now),max(meta['max_abs']),diff,max(abs(saved-mae)),*scores])
    assert len(checks)==12
    df=pd.DataFrame(checks,columns='fold model days common replay_max stored_t1_max mae_delta full_all full_without'.split())
    df.to_csv(O/'replay.csv',index=False)
    print(df.to_string(index=False))
    for d in O.glob('evaluation_*'):
        names=json.loads((d/'metadata.json').read_text())['models']
        for name,n in [('aggregate',16*len(names)),('targets',128*len(names)),('paired',120*len(names)*(len(names)-1)//2)]:
            frame=pd.read_csv(d/(name+'.csv'))
            assert len(frame)==n and np.isfinite(frame.select_dtypes('number')).all().all()
            assert not frame.duplicated().any()
        paired=pd.read_csv(d/'paired.csv')
        assert (paired.lower95<=paired.upper95).all()
        for f in e.F:
            arr=np.load(d/(f+'_daily.npy'))
            assert arr.shape==(len(np.load(O/f/'issues.npy')),4,len(names),4,8)
            np.testing.assert_allclose(arr[:,0,1],arr[:,0,4])
    for f in e.F:
        for file in (O/f).glob('*.json'):
            assert json.loads(file.read_text())['sha256']==e.sha(file.with_suffix('.npy'))
    for m in ['stgcn','pigt_v3']:
        folder=O/'smoke/F1'/m/'7'
        assert e.sha(folder/'best.pt')==json.loads((folder/'complete.json').read_text())['sha256']
    files.update(Path('src/models').glob('phase8*.py'))
    files.update(Path('src/models').glob('phase5*.py'))
    files.update(Path('src/models')/k for k in ['pigt_v2.py','phase3_baselines.py','phase4_data.py'])
    files.add(Path('tests/test_phase8.py'))
    files.add(Path('scripts/phase8_monitor/sitecustomize.py'))
    inventory=O/'artifact_inventory.csv'
    files.update(k for k in O.rglob('*') if k.is_file() and k!=inventory)
    records=[]
    for file in sorted(files):
        kind='phase8' if O in file.parents else 'input'
        if file.name=='IMPLEMENTATION_PLAN.md':
            kind='preserved'
        if file.name.startswith(('phase8','test_phase8')):
            kind='implementation'
        records.append([file.as_posix(),kind,file.stat().st_size,e.sha(file)])
    tab=pd.DataFrame(records,columns=['path','role','bytes','sha256'])
    tab.to_csv(inventory,index=False)
    print(tab.groupby('role').bytes.agg(['count','sum']),shutil.disk_usage('.'))


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('--check',action='store_true')
    args=parser.parse_args()
    if args.check:
        files=pd.read_csv(O/'artifact_inventory.csv')
        bad=[r.path for r in files.itertuples() if not Path(r.path).is_file()
             or Path(r.path).stat().st_size!=r.bytes or e.sha(Path(r.path))!=r.sha256]
        if bad:
            raise ValueError(bad)
        print('SHA-256 verified',len(files))
    else:
        verify()



