"""Engineering checks only. No training runs or outer scoring."""
import csv
import json
from pathlib import Path
import random
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from src.models.phase5_baselines import (INNER, MODELS, TRAIN, SmokeData, encode, predict,
                                         subset_stats, training_item)
from src.models.phase5_metrics import LINEAR, balanced_loss, errors, physical
from src.models.phase5_raw import OUT, ROOT, digest
from src.models.phase5_train import RUN, checkpoint, restore, seed_all, select_device


class TrainingTests(unittest.TestCase):
    def test_devices(self):
        with patch("torch.cuda.is_available",return_value=False):
            self.assertEqual(select_device("auto"),"cpu")
            with self.assertRaises(ValueError):
                select_device("cuda")
        with patch("torch.cuda.is_available",return_value=True):
            self.assertEqual(select_device("auto"),"cuda")
            self.assertEqual(select_device("cpu"),"cpu")
        with self.assertRaises(ValueError):
            select_device("mps")

    def test_seed(self):
        def draw():
            seed_all(1)
            return random.random(),np.random.rand(),torch.rand(1).item()
        self.assertEqual(draw(),draw())
        with self.assertRaises(ValueError):
            seed_all(0)

    def test_subset_boundaries(self):
        raw = np.random.default_rng(0).normal(size=(21,10,8))
        ref = np.ones((21,10,2))
        static = np.ones((10,3))
        raw[1:16,0,1] = np.nan
        ids, stats = subset_stats(raw,ref,static)
        self.assertEqual(len(ids),9)
        raw[16:] = 999
        ref[16:] = np.nan
        raw[0] = 999
        other, changed = subset_stats(raw,ref,static)
        self.assertEqual(stats,changed)
        np.testing.assert_array_equal(ids,other)
        for key,start,end,n in [("features","2022-11-02","2022-11-15",14),
                                 ("targets","2022-11-09","2022-11-16",8),
                                 ("delta","2022-11-10","2022-11-16",7)]:
            self.assertEqual((stats[key]["start"],stats[key]["end"]),(start,end))
            self.assertEqual(stats[key]["count"][0],n*9)

    def test_masked_loss(self):
        stats = dict(targets=dict(scale=[2]*8,offset=[0]*8),delta=dict(scale=[1]*8))
        linear = torch.ones(1,2,7,requires_grad=True)
        pair = torch.tensor([[[0.,1.],[1.,0.]]],requires_grad=True)
        labels = torch.zeros(1,2,9)
        labels[0,0] = float("nan")
        labels[0,1,7] = 1
        mask = torch.ones(1,2,8,dtype=torch.bool)
        mask[0,0] = False
        loss = balanced_loss(linear,pair,labels,mask,stats)
        self.assertAlmostEqual(loss.item(),3.5)
        loss.backward()
        for grad in (linear.grad,pair.grad):
            self.assertTrue(torch.isfinite(grad).all())
            self.assertEqual(grad[0,0].abs().sum(),0)
        with self.assertRaises(ValueError):
            balanced_loss(linear,pair,labels,torch.zeros_like(mask),stats)

    def test_angle_and_masked_metrics(self):
        truth = np.zeros((2,8))
        pred = np.zeros_like(truth)
        pred[:,6],truth[:,6] = [359,1],[1,359]
        truth[0,0] = np.nan
        pred[0,0] = 500
        mae,mse = errors(pred,truth,np.isfinite(truth))
        self.assertEqual((mae[0],mae[6],mse[6]),(0,2,4))
        with self.assertRaises(ValueError):
            errors(pred,truth,np.ones_like(truth,dtype=bool))

    def test_shapes_and_inverse(self):
        stats = dict(targets=dict(scale=[2]*8,offset=[7]*8))
        y = physical(np.ones((2,7)),np.array([[0.,0.],[1.,0.]]),np.array([33,44]),stats)
        np.testing.assert_array_equal(y[:,6],[33,90])
        self.assertTrue((y[:,LINEAR]==9).all())
        for cls in MODELS.values():
            with torch.inference_mode():
                z,d = cls()(torch.zeros(1,7,3,14),torch.tensor([[0,1,2],[1,2,0]]),
                            None,None,torch.zeros(1,3,7))
            self.assertEqual(tuple(z.shape),(1,3,7))
            self.assertEqual(tuple(d.shape),(1,3,2))

    def test_checkpoint(self):
        with tempfile.TemporaryDirectory() as tmp:
            file = Path(tmp)/"smoke.pt"
            checkpoint(file,dict(signature="A",weights=torch.ones(2)))
            torch.testing.assert_close(restore(file,"A")["weights"],torch.ones(2))
            with self.assertRaises(ValueError):
                restore(file,"B")

    @unittest.skipUnless((RUN/"graph.npz").exists(),"Requires local smoke cache")
    def test_lazy_isolation_and_persistence(self):
        train = SmokeData(RUN,"train")
        valid = SmokeData(RUN,"inner_validation")
        self.assertEqual([r["target_date"] for r in train.rows],TRAIN)
        self.assertEqual([r["target_date"] for r in valid.rows],INNER)
        with self.assertRaises(ValueError):
            training_item(valid,0)
        with self.assertRaises(KeyError):
            SmokeData(RUN,"outer_evaluation")
        item = training_item(train,0)
        self.assertEqual(item["x"].shape,(7,12225,13))
        self.assertEqual(train.graph["edge_index"].shape,(2,97800))
        last = item["x"][-1,:,:8]
        np.testing.assert_array_equal(predict("persistence",None,item,train.stats,None),last)
        x,base = encode(item,train.stats)
        self.assertEqual(x.shape,(7,12225,14))
        scale = train.stats["targets"]
        np.testing.assert_allclose(base*np.array(scale["scale"])[LINEAR]+
                                   np.array(scale["offset"])[LINEAR], last[:,LINEAR],atol=.0001)
        item["x"][0,0,0] = np.nan
        with self.assertRaises(ValueError):
            encode(item,train.stats)

    def test_run_record(self):
        cfg = json.loads((OUT/"baseline_execution_config.json").read_text())
        self.assertEqual(cfg["train"],TRAIN)
        self.assertEqual(cfg["inner_validation"],INNER)
        self.assertEqual(cfg["outer_evaluation"],[])
        self.assertEqual((cfg["seed"],cfg["epochs"],cfg["batch_size"]),(42,1,1))
        with (OUT/"smoke_test_results.csv").open(newline="") as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual([r["model"] for r in rows],["persistence","ridge","gru","dlinear","stgcn"])
        for row in rows:
            self.assertEqual(row["finite"],"True")
            if row["model"] in MODELS:
                self.assertEqual(row["backward"],"True")
                self.assertEqual(row["reload_exact"],"True")

    def test_historical_preservation(self):
        hashes = json.loads((OUT/"data_provenance.json").read_text())["sha256_working_tree"]
        for name in ("data/final/feature_scaler.pkl","data/graph/graph.pt",
                     "results/phase4_handoff/PIGT_daily.zip"):
            if (ROOT/name).exists():
                self.assertEqual(digest(ROOT/name),hashes[name])
        protocol = json.loads((OUT/"preprocessing_manifest.json").read_text())["protocol"]
        for name, expected in protocol.items():
            self.assertEqual(digest(OUT/name),expected)
