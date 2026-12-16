import tempfile
import unittest
from pathlib import Path
from xml.etree import ElementTree

import numpy as np
import pandas as pd
from PIL import Image

from src.models import phase4_visualize as v


class PublicationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = v.load()
        folder = tempfile.TemporaryDirectory()
        cls.addClassCleanup(folder.cleanup)
        cls.out = Path(folder.name)
        v.run(output=cls.out)

    def test_figure_formats(self):
        for i, name in enumerate(v.FIGS, 1):
            base = self.out/"plots"/f"figure_{i:02d}_{name}"
            with Image.open(base.with_suffix(".png")) as im:
                self.assertAlmostEqual(im.info["dpi"][0], 300, places=1)
                self.assertGreater(im.width, 2500)
                im.verify()
            pdf = base.with_suffix(".pdf").read_bytes()
            self.assertTrue(pdf.startswith(b"%PDF") and pdf.strip().endswith(b"%%EOF"))
            self.assertNotIn(b"/Subtype /Image", pdf)
            svg = ElementTree.parse(base.with_suffix(".svg"))
            self.assertTrue(svg.findall(".//{*}text"))
            self.assertFalse(svg.findall(".//{*}image"))

    def test_table_exports_and_index(self):
        index = (self.out/"figure_table_index.md").read_text(encoding="utf-8")
        for i, (name, frame) in enumerate(zip(v.TABLES, v.tables(self.data)), 1):
            base = self.out/"tables"/f"table_{i:02d}_{name}"
            for ext in (".csv", ".md", ".tex"):
                self.assertIn(base.with_suffix(ext).name, index)
            read = pd.read_csv(base.with_suffix(".csv"))
            pd.testing.assert_frame_equal(read, frame.reset_index(drop=True), check_dtype=False)
            tex = base.with_suffix(".tex").read_text(encoding="utf-8")
            self.assertEqual(tex.count(r"\begin{table*}"), tex.count(r"\end{table*}"))
            self.assertIn(r"\bottomrule", tex)
            if "Holm p" in frame:
                self.assertNotIn(" 0.000000 ", base.with_suffix(".md").read_text(encoding="utf-8"))
        self.assertEqual(len(list((self.out/"tables").glob("*"))), 27)
        self.assertEqual(len(list((self.out/"plots").glob("*"))), 24)

    def test_order_and_units(self):
        tables = list(v.tables(self.data))
        self.assertEqual(tables[0].Target.tolist(), v.T)
        self.assertEqual(tables[0].columns[2:].tolist(), v.NAMES)
        self.assertEqual(tables[2].Comparison.tolist(), v.PAIRS)
        self.assertIn("Effect (pp)", tables[2])
        self.assertIn("Win (%)", tables[4])
        self.assertIn("Reduction (%)", tables[3])
        self.assertIn("percentage points", v.PP)
        src = pd.read_csv(v.ROOT/"comparisons/descriptive_summary.csv").query("split == 'test'")
        for row in src.itertuples():
            self.assertAlmostEqual(tables[0].loc[v.TARGETS.index(row.target), v.LABEL[row.model]], row.mean_mae)

    def test_structural_ties_and_annotations(self):
        table = list(v.tables(self.data))[3]
        ties = table[table.Evidence == "Structural tie"]
        self.assertEqual(ties.Target.tolist(), ["SST", "Salinity", "V current", "Wind speed"])
        self.assertTrue((ties["Reduction (%)"] == 0).all() and (ties["Holm p"] == 1).all())
        svg = (self.out/"plots/figure_03_target_evidence.svg").read_text(encoding="utf-8")
        self.assertEqual(svg.count("0.00%  T"), 4)
        self.assertEqual(svg.count("%  C<"), (table.Evidence == "Candidate").sum())

    def test_intervals_and_decisions(self):
        for n in (7,14):
            for reduced in (False, True):
                values, test = v.effect(self.data,n,reduced)
                source = self.data["sci"][n]
                col = "effect_7_pp" if reduced else "effect_8_pp"
                np.testing.assert_allclose(values, source[[col,col+"_lower",col+"_upper"]])
                np.testing.assert_array_equal(test.code == 1, (test.holm_p <= .05) & (test.effect > 0))
        self.assertEqual([v.effect(self.data,7,r)[1].holm_reject.sum() for r in (False,True)], [6,2])

    def test_temporal_series(self):
        daily = self.data["series"]
        self.assertEqual(len(daily), 118)
        np.testing.assert_allclose(daily.mean(), self.data["ci"][7].difference_pp)
        np.testing.assert_array_equal((daily > 1e-9).sum(), self.data["counts"].candidate_wins)
        svg = (self.out/"plots/figure_07_temporal_reliability.svg").read_text(encoding="utf-8")
        for label in ("05 Sep","31 Dec","Trailing 7-day mean"):
            self.assertIn(label, svg)
        self.assertNotIn("01 Jan", svg)

    def test_invalid_sources(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/"missing.csv"
            with self.assertRaises(FileNotFoundError):
                v.read_csv(path)
            for bad in ["", "inf", "NaN"]:
                path.write_text("split,value\ntest,"+bad+"\n")
                with self.assertRaises(ValueError):
                    v.read_csv(path)
        broken = self.data["test"][7].copy()
        broken.loc[0,"holm_p"] = 0
        with self.assertRaises(ValueError):
            v.evidence(broken)
