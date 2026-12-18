"""Read-only consistency checks on the local Phase 5 audit record."""
import csv
import json
from datetime import date, timedelta
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]
DIR = ROOT / "results/phase5_temporal_generalization"


class LeakageRecordTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.record = json.loads((DIR/"data_provenance.json").read_text(encoding="utf-8"))["diagnostics"]
        with (DIR/"temporal_coverage.csv").open(encoding="utf-8", newline="") as stream:
            cls.rows = {row["series"]:row for row in csv.DictReader(stream)}

    def test_dates(self):
        last = None
        for name, split in zip(("train","validation","historical_test"),("train","val","test")):
            r = self.rows[name]
            first, end = map(date.fromisoformat,[r["first_date"],r["last_date"]])
            self.assertEqual([str(first),str(end),(end-first).days+1],self.record["targets"][split])
            self.assertEqual(first-date.fromisoformat(r["first_input_start"]),timedelta(days=7))
            self.assertEqual(end-date.fromisoformat(r["last_issue_date"]),timedelta(days=1))
            if last:
                self.assertEqual(first,last+timedelta(days=1))
            last = end
        self.assertEqual(sum(r[2] for r in self.record["targets"].values()),785)
        self.assertEqual(int(self.rows["reconstructed_train"]["distinct_days"]),549-7)

    def test_scaling(self):
        for group in self.record["scaler"]["samples"].values():
            self.assertEqual(set(group.values()),{554*self.record["nodes"]})
        for checks in self.record["merged"].values():
            self.assertLess(checks["max_z_error"],1e-6)
            self.assertLess(abs(checks["mean_error"]),1e-8)
            self.assertLess(abs(checks["std_error"]),1e-8)
        self.assertLess(self.record["calendar_max_error"],1e-6)

    def test_geometry_and_gaps(self):
        self.assertTrue(self.record["static_constant"])
        self.assertEqual(self.record["mask"]["train_only_extra"],0)
        self.assertEqual(self.record["graph"]["edges"],8*self.record["nodes"])
        self.assertLess(self.record["graph"]["max_distance_error"],1e-6)
        raw = self.record["raw_checks"]
        self.assertEqual(raw["wave"]["empty_stencils"],0)
        self.assertEqual(sum(raw["era_missing"].values()),0)
        for k in ("sst","salinity","u_current","v_current"):
            self.assertEqual(raw[k]["missing"],0)
            self.assertEqual(raw[k]["max_difference"],0)

    def test_training_records(self):
        rows = self.record["training"]
        self.assertEqual(len(rows),12)
        self.assertEqual({r["windows"] for r in rows},{542})
        self.assertEqual({r["seed"] for r in rows},{7,21,42})

    def test_findings(self):
        with (DIR/"leakage_findings.csv").open(encoding="utf-8",newline="") as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows),len({r["issue_id"] for r in rows}))
        for row in rows:
            self.assertTrue(all(row.values()))
            self.assertIn(row["severity"],{"Critical","High","Medium","Low","Informational"})
            self.assertIn(row["classification"],{"confirmed leakage","potential leakage","no leakage",
                                                 "operational limitation","insufficient evidence","selection bias"})
            self.assertRegex(row["file_and_lines"],r":\d+")
