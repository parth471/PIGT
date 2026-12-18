"""Tier A device checks without fitting or reading evaluation labels."""
import csv
import unittest
from unittest.mock import patch

import torch

from src.models.phase5_device_benchmark import (
    BATCHES, NAMES, OUT, RUN, SmokeV3, graph_probe, projections, trial, verify_subset, worker
)


class BenchmarkTests(unittest.TestCase):
    def test_smoke_restrictions(self):
        self.assertEqual(BATCHES,(1,2,4))
        self.assertEqual(NAMES,("gru","dlinear","stgcn","pigt_v3"))
        for args in [("other",1,"cpu"),("gru",8,"cpu"),("gru",1,"mps")]:
            with self.assertRaises(ValueError):
                trial(*args)

    @unittest.skipUnless((RUN/"graph.npz").exists(),"Requires local smoke cache")
    def test_same_subset(self):
        verify_subset()

    def test_v3_structure(self):
        model = SmokeV3()
        self.assertEqual(model.hidden,32)
        self.assertTrue(model.use_gradients and model.use_graph)
        self.assertFalse(model.use_skip)
        self.assertFalse(hasattr(model,"linear_skip") or hasattr(model,"dir_skip"))
        self.assertEqual(len(model.temporal_transformer.layers),1)

    def test_graph_reduction(self):
        graph_probe("cpu")

    def test_oom_record(self):
        with patch("src.models.phase5_device_benchmark.trial",
                   side_effect=torch.cuda.OutOfMemoryError("fixture")), \
             patch("src.models.phase5_device_benchmark.save") as save:
            worker("gru",1,"cuda")
        row = save.call_args.args[1]
        self.assertEqual(row["status"],"oom")
        self.assertIsNone(row["cpu_over_gpu"])
        self.assertIsNone(row["train_epoch_s"])

    def test_budget_respects_batch_and_failures(self):
        def fixture(device,batch,seconds,status):
            return dict(model="gru",device=device,batch=batch,train_window_s=seconds,
                        validation_4_s=4.,status=status,reserved_bytes=1024)
        rows = [fixture("cpu",4,1.,"ok"),fixture("cuda",4,0.,"oom"),
                fixture("cuda",1,.001,"ok")]
        results = [r for r in projections(rows) if r["model"]=="gru"]
        self.assertEqual(len(results),3)
        self.assertEqual(results[0]["cap_s"],30*(369+49))
        self.assertTrue(all(r["recommended"] and r["device"]=="cpu" for r in results))
        rows.append(fixture("cuda",4,.5,"ok"))
        selected = [r for r in projections(rows) if r["model"]=="gru" and r["recommended"]]
        self.assertEqual([r["device"] for r in selected],["cuda"]*3)
        rows[-1]["reserved_bytes"] = 6*2**30
        selected = [r for r in projections(rows) if r["model"]=="gru" and r["recommended"]]
        self.assertEqual([r["device"] for r in selected],["cpu"]*3)

    def test_measured_record(self):
        with (OUT/"device_benchmark.csv").open(newline="") as stream:
            rows = list(csv.DictReader(stream))
        cpu = [r for r in rows if r["device"]=="cpu"]
        gpu = [r for r in rows if r["device"]=="cuda"]
        self.assertEqual([(r["model"],r["batch"]) for r in gpu],
                         [(r["model"],r["batch"]) for r in cpu])
        self.assertEqual([(r["model"],int(r["batch"])) for r in cpu],
                         [(name,b) for b in BATCHES for name in NAMES])
        for r in cpu:
            self.assertEqual(r["finite"],"True")
            self.assertAlmostEqual(float(r["train_epoch_s"]),8*float(r["train_window_s"]))
            for key in ("cpu_over_gpu","allocated_bytes","reserved_bytes"):
                self.assertEqual(r[key],"")
        for r in rows:
            if r["device"]!="cuda":
                continue
            if r["status"]!="ok":
                self.assertFalse(r["cpu_over_gpu"])
                continue
            match = next(x for x in cpu if (x["model"],x["batch"])==(r["model"],r["batch"]))
            self.assertAlmostEqual(float(r["cpu_over_gpu"]),
                                   float(match["train_epoch_s"])/float(r["train_epoch_s"]))
            self.assertEqual(r["finite"],"True")
            self.assertGreater(int(r["allocated_bytes"]),0)
            self.assertGreaterEqual(int(r["reserved_bytes"]),int(r["allocated_bytes"]))

    @unittest.skipUnless(torch.cuda.is_available(),"Requires CUDA build")
    def test_cuda_deterministic_reduction(self):
        with patch.dict("os.environ", CUBLAS_WORKSPACE_CONFIG=":4096:8"):
            before = torch.are_deterministic_algorithms_enabled()
            try:
                torch.use_deterministic_algorithms(True)
                graph_probe("cuda")
            finally:
                torch.use_deterministic_algorithms(before)
