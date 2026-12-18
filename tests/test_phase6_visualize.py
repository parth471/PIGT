import json
import unittest
from PIL import Image
from src.models import phase6_visualize as v

class PublicationVisualizationTests(unittest.TestCase):
    def test_table_source_numerical_agreement_and_determinism(self):
        d=v.source_tables(); out=v.tables(d)
        self.assertEqual(v.csv_text(out["regional_eight_target_skill"]),v.csv_text(d["agg"]))
        self.assertEqual(v.csv_text(out["target_performance"]),v.csv_text(d["spatialmetrics"]))
        self.assertEqual(v.csv_text(out["posthoc_high_resolution"]),v.csv_text(d["hi"]))
        self.assertEqual(v.csv_text(out["regional_eight_target_skill"]),v.csv_text(out["regional_eight_target_skill"]))

    def test_figure_inventory_formats_resolution_and_disclosure(self):
        root=v.DEST; inv=json.loads((root/"visualization_inventory.json").read_text(encoding="utf8"))
        self.assertEqual(inv["figures"],14); self.assertGreaterEqual(inv["raster_dpi"],300)
        self.assertEqual(inv["bootstrap_inference_rerun"],False)
        self.assertIn("post hoc",inv["posthoc_label"])
        for name in v.FIGURE_NAMES:
            for ext in ("png","pdf","svg"):
                f=root/"figures"/f"{name}.{ext}"
                self.assertTrue(f.exists() and f.stat().st_size>1000)
            with Image.open(root/"figures"/f"{name}.png") as im:
                self.assertGreaterEqual(im.info.get("dpi",(0,0))[0],300)
                self.assertGreater(im.width,600)
        self.assertIn("POST HOC",(root/"figure_table_index.md").read_text(encoding="utf8"))

    def test_tables_and_checksums(self):
        inv=json.loads((v.DEST/"visualization_inventory.json").read_text(encoding="utf8"))
        self.assertEqual(inv["tables"],15)
        self.assertEqual(len(inv["outputs"]),89)
        for x in inv["outputs"]:
            p=v.ROOT/x["path"]
            self.assertEqual(v.sha(p),x["sha256"])
            self.assertEqual(p.stat().st_size,x["bytes"])
        for f in (v.DEST/"tables").glob("*.csv"):
            self.assertTrue(f.with_suffix(".md").exists() and f.with_suffix(".tex").exists())


