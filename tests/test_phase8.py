"""Run from repository root with .venv_cuda, unittest discovery."""
import unittest
from unittest.mock import patch
from types import SimpleNamespace
from tempfile import TemporaryDirectory
import numpy as np
import pandas as pd
from src.models import phase8 as p, phase8_direct as direct, phase8_evaluate as ev


class Verification(unittest.TestCase):
    def test_boundaries(self):
        rows=pd.read_csv(p.OUT/'origins.csv')
        bounds=pd.read_csv(p.P5/'fold_boundaries.csv').set_index('fold')
        for (fold,split),g in rows.groupby(['fold','split']):
            start,end=[np.datetime64(bounds.loc[fold,split+'_'+k]) for k in ('start','end')]
            issue=g.issue.to_numpy('datetime64[D]')
            np.testing.assert_array_equal(issue,np.arange(start-1+int(split=='train'),end-6))
            np.testing.assert_array_equal(issue-6,g.start.to_numpy('datetime64[D]'))
            for h in p.H:
                np.testing.assert_array_equal(g['t'+str(h)].to_numpy('datetime64[D]'),issue+h)
        self.assertEqual((rows.split=='outer_evaluation').sum(),348)
        self.assertIn('2024-02-29',rows[rows.split=='outer_evaluation'].issue.tolist())

    def test_future_poison_and_feedback(self):
        rng=np.random.default_rng(7)
        d=SimpleNamespace(raw=rng.normal(size=(20,3,8)).astype('f4'),age=np.zeros((20,3,8),'u1'),
            ids=np.arange(3),means=np.zeros((20,8)),nodes=np.arange(3),stats={},
            graph={'static':rng.normal(size=(3,3)).astype('f4')})
        dates=np.array([p.START+8])
        last=d.raw[8].copy()
        def step(m,model,graph,items,stats):
            x=items[0]['x']
            np.testing.assert_array_equal(x[-1,:,8:11],d.graph['static'])
            return x[None,-1,:,:8]+1
        with patch.object(p,'predict',step):
            before=dict(p.rollout(d,dates,'toy',None,None))
            d.raw[9:]=np.nan
            after=dict(p.rollout(d,dates,'toy',None,None))
        for h in p.H:
            np.testing.assert_array_equal(before[h],after[h])
            np.testing.assert_allclose(after[h][0],last+h,atol=1e-6)

    def test_direct_and_calendar(self):
        d=p.dataset('F1','train')
        for h in p.H:
            a=direct.Direct(d,h)
            for i in [0,-1]:
                t=int((a.days[i]-p.START).astype(int))
                np.testing.assert_array_equal(a[i]['y'],d.raw[t+h,d.ids])
                np.testing.assert_array_equal(a[i]['x'],d[int(d.usable_indices[i if i==0 else -7])]['x'])
        items=p.frames(d,a.days[:1])
        p.advance(items,np.zeros((1,12225,8)),a.days[:1]+1)
        np.testing.assert_allclose(items[0]['x'][:,0,11:],p.calendar(np.arange(2,9)),atol=1e-7)

    def test_weights(self):
        w=np.load('data/phase6/spatial/weights.npy')
        for f in p.FOLDS:
            g=np.load('data/phase5/B/'+f+'/graph.npz')
            z,y,x=g['static'].T
            mask=np.array([z>0,z<=200,z>200,y<15,y>=15,x<85,x>=85])
            np.testing.assert_array_equal(mask,w[1])
            np.testing.assert_allclose(mask*np.cos(np.radians(y)),w[0])
            self.assertEqual(len(np.unique(g['nodes'])),12225)

    def test_wrap(self):
        a=np.zeros((2,8)); b=a.copy()
        a[:,6]=[359,1]; b[:,6]=[1,359]
        np.testing.assert_array_equal(ev.error(a,b)[:,6],[2,2])

    def test_blocks_and_salt(self):
        w=ev.blocks(115,14,np.random.default_rng(42),100)
        np.testing.assert_allclose(w.sum(1),1)
        a=np.ones((2,8)); a[1,1]=.2
        np.testing.assert_allclose(ev.skill(a)[1,-2:],[10,0])

    def test_recovery(self):
        with TemporaryDirectory() as tmp:
            folder=p.Path(tmp)
            for epoch in [1,2]:
                direct.save(folder,dict(epoch=epoch,signature='test'))
            self.assertEqual(direct.resume(folder,'test')['epoch'],2)
            (folder/'resume0.pt').write_bytes(b'incomplete')
            self.assertEqual(direct.resume(folder,'test')['epoch'],1)
            with self.assertRaises(ValueError):
                direct.resume(folder,'wrong')

    def test_queue(self):
        jobs=p.read(p.OUT/'queue.json')
        self.assertEqual({(j['model'],j['fold'],j['h']) for j in jobs},
                         {(m,f,h) for m in ['stgcn','pigt_v3'] for f in p.FOLDS for h in p.H[1:]})
        self.assertEqual(len(jobs),18)


if __name__=='__main__':
    unittest.main()

