"""Local integration checks plus a deliberately missing evaluation label."""
import csv
import json
import pickle
import unittest
import numpy as np

from src.models.phase5_dataset import (Phase5Dataset, circular_inputs, circular_targets,
                                       history, manifest, transform)
from src.models.phase5_raw import CACHE, OUT, ROOT, START, digest


class DatasetTests(unittest.TestCase):
    def test_missing_evaluation_label(self):
        ds = Phase5Dataset.__new__(Phase5Dataset)
        ds.rows = [dict(target_date=str(START+7))]
        ds.raw = np.ones((10,2,8),dtype="f4")
        ds.raw[7,1,0] = np.nan
        ds.age = np.zeros_like(ds.raw,dtype="u1")
        ds.means = np.zeros((10,8))
        ds.ids = ds.nodes = np.arange(2)
        ds.graph = dict(static=np.ones((2,3)))
        ds.scaled = False
        before = ds[0]
        ds.raw[8:] = 999
        after = ds[0]
        self.assertFalse(after["valid_targets"][1,0])
        self.assertFalse(after["observed_targets"][1,0])
        self.assertTrue(np.isnan(after["y"][1,0]))
        np.testing.assert_array_equal(before["y"],after["y"])
        np.testing.assert_array_equal(before["x"],after["x"])
        with self.assertRaises(ValueError):
            history(ds.raw,ds.ids,ds.age,ds.means,6)
        with self.assertRaises(IndexError):
            ds[1]

    def test_calendar_and_counts(self):
        rows = manifest()
        outer = [r["target_date"] for r in rows if r["split"] == "outer_evaluation"]
        self.assertEqual(len(set(outer)),366)
        with (OUT/"preprocessing_summary.csv").open(newline="") as stream:
            summary = list(csv.DictReader(stream))
        self.assertEqual([int(r["nominal"]) for r in summary],[370,49,121,491,49,123,614,49,122])
        self.assertEqual([int(r["usable"]) for r in summary],[369,49,121,490,49,123,613,49,122])
        for r in summary:
            self.assertEqual(r["complete"],r["usable"])
        with self.assertRaises(ValueError):
            Phase5Dataset("F4","train")

    @unittest.skipUnless((CACHE/"daily.npy").exists(),"Requires local Phase 5 cache")
    def test_lazy_windows_and_spawn(self):
        ds = Phase5Dataset("F1","train")
        self.assertIsInstance(ds.raw,np.memmap)
        self.assertFalse(ds.raw.flags.writeable)
        self.assertEqual(len(ds),370)
        self.assertEqual(ds.usable_indices.tolist(),list(range(1,370)))
        self.assertFalse(ds[0]["valid_targets"].any())
        self.assertTrue(ds[0]["observed_targets"].all())
        row = ds[1]
        self.assertEqual(row["target_date"],"2022-11-09")
        self.assertEqual(row["x"].shape,(7,12225,13))
        self.assertEqual(row["y"].shape,(12225,8))
        self.assertTrue(row["valid_targets"].all())
        self.assertEqual(circular_inputs(row["x"]).shape[-1],14)
        self.assertEqual(circular_targets(row["y"]).shape[-1],9)
        np.testing.assert_allclose(transform(row["x"],ds.stats["features"],True)[:,:,:8],
                                   ds.raw[1:8,ds.ids,:],atol=.0001)
        blob = pickle.dumps(ds)
        self.assertLess(len(blob),100000)
        np.testing.assert_array_equal(pickle.loads(blob)[1]["x"],row["x"])

    @unittest.skipUnless((CACHE/"daily.npy").exists(),"Requires local Phase 5 cache")
    def test_artifact_integrity_and_order(self):
        report = json.loads((OUT/"preprocessing_manifest.json").read_text())
        for name, item in report["files"].items():
            self.assertEqual(digest(CACHE/name),item["sha256"])
        for name, sha in report["protocol"].items():
            self.assertEqual(digest(OUT/name),sha)
        with np.load(CACHE/"sources.npz") as sources:
            for fold in ("F1","F2","F3"):
                with np.load(CACHE/fold/"graph.npz") as graph:
                    ids = graph["indices"]
                    np.testing.assert_array_equal(graph["static"],sources["static"][ids])
                    np.testing.assert_array_equal(graph["nodes"],sources["nodes"][ids])
                    src,dst = graph["edge_index"]
                    self.assertTrue(np.all(src!=dst))
                    self.assertTrue(np.all(np.bincount(src)==8))
                    points = graph["static"][:,1:]
                    np.testing.assert_allclose(graph["distance"],np.linalg.norm(points[src]-points[dst],axis=1))
            self.assertEqual(sources["wave_source_index"][0],-1)
            self.assertEqual(len(sources["era_source_index"]),792*4)

    def test_original_artifacts(self):
        record = json.loads((OUT/"data_provenance.json").read_text())
        hashes = record["sha256_working_tree"]
        for name in ("data/final/feature_scaler.pkl","data/final/node_mask.npy",
                     "data/final/metadata.json","data/processed/merged_bob_daily.nc"):
            if (ROOT/name).exists():
                self.assertEqual(digest(ROOT/name),hashes[name])
        report = json.loads((OUT/"preprocessing_manifest.json").read_text())
        for item in report["sources"].values():
            self.assertEqual(item["sha256"],hashes["data/raw/"+item["file"]])
