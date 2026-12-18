"""Isolated integration tests. All "outer" fixtures are fabricated in memory."""
import contextlib
import io
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from src.models import phase5_queue as q
from src.models import phase5_full_fold as runner


class Fixture:
    def __init__(self,fold,split,scaled=False):
        assert not scaled
        self.nodes = np.arange(12)
        self.graph = dict(edge_index=np.stack([self.nodes,np.roll(self.nodes,1)]))
        plan = q.plan()
        unit = dict(offset=[0.]*8,scale=[1.]*8)
        self.stats = dict(fold=fold,wind="B",features_order=plan["features"],
                          targets_order=plan["targets"],features=dict(offset=[0.]*13,scale=[1.]*13),
                          targets=unit,delta=unit)
        self.start = {"train":0,"inner_validation":10,"outer_evaluation":20}[split]
        self.usable_indices = np.arange({"train":7,"inner_validation":5,"outer_evaluation":3}[split])
        self.rows = [dict(split=split) for _ in self.usable_indices]

    def __getitem__(self,i):
        rng = np.random.default_rng(self.start+i)
        x = rng.normal(size=(7,12,13)).astype("f4")
        y = rng.normal(size=(12,8)).astype("f4")
        y[0,0] = np.nan
        return dict(x=x,y=y,nodes=self.nodes,valid_targets=np.isfinite(y),
                    target_date=str(np.datetime64("2001-01-01")+self.start+i))


def fixture_run(path,name="dlinear",device="cpu"):
    cfg = q.plan()
    cfg.update(counts={"F1":[7,5,3]},epochs=3,nodes=12,edges=12)
    def load(fold,split,scaled):
        if split=="outer_evaluation":
            assert (path/"frozen.json").is_file() and (path/"best.pt").is_file()
        return Fixture(fold,split,scaled)
    path.mkdir(exist_ok=True)
    runner.seed_all(1)
    with patch.object(q,"STOP",path/"halt"),contextlib.redirect_stdout(io.StringIO()):
        runner.execute(path,"F1",name,device,cfg,load,q.signature())
    q.verify(path,"F1",name)


class FullFoldTests(unittest.TestCase):
    @unittest.skipUnless((q.ROOT/"data/phase5/B/F1/graph.npz").exists(),"Requires local B cache")
    def test_real_f1_bounded_adapter(self):
        # This check reads only four training histories and one inner date.
        # All optimization and checkpoint tests use the synthetic fixture.
        train = runner.Phase5Dataset("F1","train",scaled=False)
        inner = runner.Phase5Dataset("F1","inner_validation",scaled=False)
        self.assertEqual((len(train.usable_indices),len(inner.usable_indices)),(369,49))
        self.assertEqual(train.stats["targets"]["end"],"2023-11-12")
        self.assertEqual(train.stats["features"]["end"],"2023-11-11")
        self.assertEqual(train.stats["delta"]["end"],"2023-11-12")
        items = next(runner.batches(train,train.usable_indices[:4]))
        self.assertEqual(items[0]["target_date"],"2022-11-09")
        self.assertEqual(inner[0]["target_date"],"2023-11-13")
        np.testing.assert_array_equal(inner.nodes,train.nodes)
        for item in items+[inner[0]]:
            x,base = runner.encode(item,train.stats)
            self.assertEqual(x.shape,(7,12225,14))
            self.assertEqual(base.shape,(12225,7))
            self.assertTrue(np.isfinite(runner.labels(item,train.stats)).all())

    def test_forced_exit_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"recover"
            proc = subprocess.run([sys.executable,"-m","test_phase5_full_fold",str(path)],
                                  cwd=q.ROOT,env=dict(os.environ,PYTHONPATH=os.pathsep.join(
                                      [str(q.ROOT),str(q.ROOT/"tests")])),timeout=120)
            self.assertEqual(proc.returncode,73)
            self.assertTrue((path/"state-0001.json").exists())
            self.assertFalse((path/"complete.json").exists())
            fixture_run(path)
            reference = Path(tmp)/"continuous"
            fixture_run(reference)
            a,b = [runner.latest(p,q.signature()) for p in (path,reference)]
            self.assertEqual(a["scheduler"],b["scheduler"])
            for key,value in a["weights"].items():
                self.assertTrue(torch.equal(value,b["weights"][key]))
            for group in a["optimizer"]["state"]:
                for k,v in a["optimizer"]["state"][group].items():
                    self.assertTrue(torch.equal(v,b["optimizer"]["state"][group][k]))
            self.assertEqual(q.read(path/"frozen.json")["selected_epoch"],
                             q.read(reference/"frozen.json")["selected_epoch"])
            for split in q.SPLITS:
                np.testing.assert_array_equal(np.load(path/split/"predictions.npy"),
                                              np.load(reference/split/"predictions.npy"))

    def test_all_methods_and_completion_protection(self):
        with tempfile.TemporaryDirectory() as tmp:
            for name in q.MODELS:
                path = Path(tmp)/name
                fixture_run(path,name)
                out = path/"outer_evaluation"
                self.assertEqual(np.load(out/"predictions.npy").shape,(3,12,8))
                self.assertEqual(np.load(out/"daily_mae.npy").shape,(3,8))
                self.assertFalse(np.load(out/"valid.npy")[:,0,0].any())
                metrics = q.read(out/"metrics.json")
                if name=="persistence":
                    self.assertEqual(metrics["aggregate_skill_pct"],0)
                if name in runner.MODELS:
                    self.assertEqual(q.read(path/"frozen.json")["selected_epoch"],
                                     1+np.argmin([r["inner_loss"] for r in q.read(path/"history.json")]))
                with self.assertRaises(ValueError):
                    fixture_run(path,name)
                (out/"dates.npy").write_bytes(b"damage")
                with self.assertRaises(ValueError):
                    q.verify(path,"F1",name)

    @unittest.skipUnless(torch.cuda.is_available(),"Requires CUDA")
    def test_cuda_integration(self):
        with tempfile.TemporaryDirectory() as tmp:
            for name in ("gru","stgcn"):
                fixture_run(Path(tmp)/name,name,"cuda")

    def test_ridge_streaming_matches_direct(self):
        rng = np.random.default_rng(8)
        x = rng.normal(size=(300,98))
        y = rng.normal(size=(300,9))
        mask = rng.random((300,8))>.1
        mask[:100] = True
        fit = runner.Ridge()
        for part in (slice(100),slice(100,None)):
            fit.add(x[part],y[part],mask[part])
        weights = fit.solve().numpy()
        for j,c in enumerate(runner.LINEAR+[6,6]):
            a = np.column_stack([x[mask[:,c]],np.ones(mask[:,c].sum())])
            opt = np.linalg.lstsq(np.vstack([a,np.eye(99)[:-1]]),
                                  np.r_[y[mask[:,c],j],np.zeros(98)],rcond=None)[0]
            np.testing.assert_allclose(weights[:,j],opt,atol=1e-10)

    def test_corrupt_latest_rolls_back(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            for i in (1,2):
                runner.commit_state(path,dict(signature="test",step=i))
            (path/"state-0002.pt").write_bytes(b"broken")
            self.assertEqual(runner.latest(path,"test")["step"],1)
            with self.assertRaises(ValueError):
                runner.latest(path,"different")

    def test_split_and_nonfinite_guards(self):
        data = Fixture("F1","inner_validation")
        model = runner.MODELS["gru"]()
        with self.assertRaises(ValueError):
            runner.pass_loss(model,data,None,object())
        item = data[0]
        item["x"][0,0,0] = np.nan
        with patch.object(Fixture,"__getitem__",return_value=item),self.assertRaises(ValueError):
            runner.pass_loss(model,data,torch.zeros((2,1),dtype=torch.long))

    def test_plan_and_disk(self):
        cfg = q.plan()
        self.assertEqual(cfg["counts"],{"F1":[369,49,121],"F2":[490,49,123],"F3":[613,49,122]})
        self.assertEqual(cfg["neural"],q.read(q.OUT/"experiment_config.json")["neural"])
        self.assertEqual(cfg["epochs"],30)
        self.assertNotIn("pigt_v3",q.MODELS)
        with patch.object(q.shutil,"disk_usage") as usage:
            usage.return_value.free = 0
            with self.assertRaises(ValueError):
                q.disk_check(cfg,[("F1","gru")])

    def test_queue_skip_and_stop(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root/"F1"/"persistence"
            path.parent.mkdir()
            fixture_run(path,"persistence")
            with patch.object(q,"BASE",root),patch.object(q,"STATUS",root/"status.csv"), \
                 patch.object(q,"STOP",root/"stop"),patch.object(q.subprocess,"run") as worker, \
                 contextlib.redirect_stdout(io.StringIO()):
                with patch.object(sys,"argv",["queue","run","--fold","F1","--model","persistence"]):
                    q.main()
                worker.assert_not_called()
                with patch.object(sys,"argv",["queue","stop"]):
                    q.main()
                with patch.object(sys,"argv",["queue","run","--model","gru"]),self.assertRaises(ValueError):
                    q.main()
                worker.assert_not_called()


if __name__=="__main__":
    original = runner.commit_state
    def interrupt(path,state):
        original(path,state)
        os._exit(73)
    with patch.object(runner,"commit_state",interrupt):
        fixture_run(Path(sys.argv[1]))
