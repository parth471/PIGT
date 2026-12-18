"""Isolated v3 integration, dropout recovery and baseline schema regression."""
import contextlib
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from src.models import phase5_pigt_queue as queue
from src.models import phase5_pigt_worker as w
from src.models import phase5_queue as q
from src.models.phase5_baselines import SmokeData
from src.models.phase5_train import RUN
from test_phase5_full_fold import Fixture


class Tiny(Fixture):
    """No local daily records. Only the synthetic fixture's dates are visible."""
    def __init__(self,fold,split,scaled=False):
        super().__init__(fold,split,scaled)
        self.graph.update(edge_attr=np.ones((12,5),"f4"),grad_weights=np.ones((12,2),"f4"))


class PigtTests(unittest.TestCase):
    def test_plan(self):
        cfg = queue.plan()
        self.assertEqual(cfg["microbatch"]*cfg["accumulation_steps"],4)
        self.assertEqual(cfg["epochs"],30)
        self.assertEqual(cfg["seed"],42)
        self.assertEqual(cfg["nodes"],12225)
        self.assertEqual(cfg["edges"],97800)
        self.assertNotEqual(queue.BASE,q.BASE)
        self.assertNotEqual(queue.STOP,q.STOP)
        self.assertEqual(sum(p.numel() for p in w.SmokeV3().parameters()),27481)

    def test_uneven_group_and_masks(self):
        w.seed_all(1)
        data = Tiny("F1","train")
        items = [data[i] for i in range(3)]
        for item in items[:2]:
            item["valid_targets"][:,6] = False
            item["y"][:,6] = np.nan
        graph = w.graph_for(data,"cpu")
        model,opt,_ = w.acc.setup("cpu")
        model.eval()
        loss,grad = w.group_step(model,opt,items,data.stats,graph)
        self.assertTrue(np.isfinite([loss,grad]).all())
        self.assertTrue(all(s["step"].item()==1 for s in opt.state.values()))
        for item in items:
            item["valid_targets"][:,6] = False
        with self.assertRaises(ValueError):
            w.group_step(model,opt,items,data.stats,graph)

    def test_no_split_crossing(self):
        with self.assertRaises(ValueError):
            w.train_epoch(None,None,Tiny("F1","inner_validation"),None,None)
        with self.assertRaises(ValueError):
            w.inner_loss(None,Tiny("F1","outer_evaluation"),None)
        with self.assertRaises(ValueError):
            w.export(Path("absent"),None,None,None,"outer_evaluation",None)
        ref = dict.fromkeys(queue.ALIGN,"expected")
        for key in ref:
            with self.assertRaises(ValueError):
                queue.aligned({**ref,key:"changed"},ref)

    def recovery(self,device):
        with tempfile.TemporaryDirectory() as tmp,contextlib.redirect_stdout(io.StringIO()):
            root = Path(tmp)
            cfg = queue.plan()
            cfg.update(counts={"F1":[7,5,3]},epochs=3,nodes=12,edges=12)
            baseline = root/"baseline"
            baseline.mkdir()
            with patch.object(q,"STOP",root/"unused"):
                baseline_cfg = dict(cfg,devices=q.plan()["devices"])
                w.base.execute(baseline,"F1","persistence","cpu",baseline_cfg,Tiny,q.signature())
            ref = q.read(baseline/"complete.json")["files"]
            resumed,control = root/"resumed",root/"control"
            def run(path):
                w.seed_all(1)
                path.mkdir(exist_ok=True)
                def loader(fold,split,scaled):
                    if split=="outer_evaluation":
                        self.assertTrue((path/"frozen.json").exists())
                    return Tiny(fold,split,scaled)
                w.execute(path,"F1",device,cfg,loader,ref)
                queue.verify(path,"F1",ref)
            stop = root/"pause"
            with patch.object(queue,"STOP",stop):
                real_commit = w.base.commit_state
                def halt(path,state):
                    real_commit(path,state)
                    stop.touch()
                with patch.object(w.base,"commit_state",halt),self.assertRaises(w.base.Pause):
                    run(resumed)
                self.assertFalse((resumed/"frozen.json").exists())
                self.assertFalse((resumed/"outer_evaluation").exists())
                stop.unlink()
                run(resumed)
                run(control)
                with self.assertRaises(ValueError):
                    run(resumed)
            with self.assertRaises(ValueError):
                w.base.latest(resumed,queue.signature()+"-F2")
            a,b = [w.base.latest(path,queue.signature()+"-F1") for path in (resumed,control)]
            self.assertEqual(a["scheduler"],b["scheduler"])
            self.assertEqual(a["best_epoch"],b["best_epoch"])
            self.assertEqual(a["history"][-1]["optimizer_steps"],6)
            self.assertEqual(a["scheduler"]["last_epoch"],3)
            for k,v in a["weights"].items():
                self.assertTrue(torch.equal(v,b["weights"][k]),k)
            for group in a["optimizer"]["state"]:
                for k,v in a["optimizer"]["state"][group].items():
                    self.assertTrue(torch.equal(v,b["optimizer"]["state"][group][k]))
            for s in q.SPLITS:
                self.assertEqual(q.sha(control/s/"predictions.npy"),q.sha(resumed/s/"predictions.npy"))
                self.assertEqual(set(q.read(resumed/s/"metrics.json")),set(q.read(baseline/s/"metrics.json")))
            (resumed/"nodes.npy").write_bytes(b"corrupt")
            with self.assertRaises(ValueError):
                queue.verify(resumed,"F1",ref)

    def test_cpu_recovery(self):
        self.recovery("cpu")

    @unittest.skipUnless(torch.cuda.is_available(),"Requires CUDA")
    def test_cuda_recovery(self):
        self.recovery("cuda")

    @unittest.skipUnless(torch.cuda.is_available() and (RUN/"graph.npz").exists(),"Local CUDA smoke")
    def test_cuda_smoke_only(self):
        w.seed_all(4)
        w.acc.verify_subset()
        train = SmokeData(RUN,"train")
        model,opt,_ = w.acc.setup("cuda")
        graph = w.graph_for(train,"cuda")
        loss,norm = w.group_step(model,opt,[train[i] for i in range(4)],train.stats,graph)
        self.assertTrue(np.isfinite([loss,norm]).all())
        score = w.inner_loss(model,SmokeData(RUN,"inner_validation"),graph)
        self.assertTrue(np.isfinite(score))
