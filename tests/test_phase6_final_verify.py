import json
import unittest
from pathlib import Path
from src.models import phase6_final_verify as f
from src.models.phase5_queue import ROOT

class FinalPhase6VerificationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dest=ROOT/"results/phase6_spatial_extremes"

    def test_experiment_and_bootstrap_totals_match_saved_products(self):
        inv=json.loads((self.dest/"scientific_artifact_inventory.json").read_text(encoding="utf8"))
        self.assertEqual(len(inv["experiments"]),18)
        self.assertEqual(sum(len(x["files"]) for x in inv["experiments"]),360)
        m=json.loads((self.dest/"reproducibility_manifest.json").read_text(encoding="utf8"))
        v=m["verification"]
        self.assertEqual((v["original_bootstrap_hypotheses"],v["original_rejections"],v["original_withheld"]),(2450,38,85))
        self.assertEqual((v["posthoc_rejections"],v["posthoc_pigt"],v["posthoc_baseline"]),(759,740,19))

    def test_publication_allowlist_unique_complete_and_excludes_data(self):
        lines=(self.dest/"publication_allowlist.txt").read_text(encoding="utf8").splitlines()
        self.assertEqual(len(lines),len(set(lines)))
        for item in lines:
            p=Path(item)
            self.assertTrue(p.is_file(),item)
            self.assertNotIn(".gitignore",item)
            self.assertFalse(item.startswith(("data/",".venv/",".venv_cuda/")),item)
        self.assertIn("results/phase6_spatial_extremes/FINAL_REPORT.md",lines)

    def test_readonly_verifier_guard_constants(self):
        self.assertEqual(f.BASE,"0157f4741c9e76b17d46e7038ea140a1aa4f109d")
        self.assertEqual(f.DEST,self.dest)
        self.assertTrue(callable(f.verify))
