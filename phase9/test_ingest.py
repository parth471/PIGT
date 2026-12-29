"""Run in the CPU environment after phase9.overlap has populated the cache."""
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
from .ingest import ocean
from .ingest import stage, FIELDS
from .engine import Engine, p

physics = Path("data/raw/copernicus_physics")
paths = dict(zip(FIELDS,[physics/(name+"_bob.nc") for name in ("thetao","so","currents","currents")]
                 +[Path("data/raw/copernicus_wave/vhm0_bob.nc")]))
cache = Path(tempfile.gettempdir())/"pigt9weather"


class Sources(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.engine = Engine("F3","cpu")

    def test_ocean(self):
        days = np.datetime64("2024-10-17")+np.arange(7)
        actual,_ = ocean(paths,days,self.engine.graph["static"][:,1:])
        raw = np.load("data/phase5/B/daily.npy","r")
        start = int((days[0]-p.START).astype(int))
        np.testing.assert_array_equal(actual.astype("f4"),raw[start:start+7,self.engine.graph["indices"],:5])

    def test_future(self):
        with self.assertRaises(ValueError):
            stage(self.engine,"2024-10-23",paths,cache,asof=datetime(2024,10,23,18,tzinfo=timezone.utc))

    def test_missing(self):
        with self.assertRaisesRegex(ValueError,"Missing"):
            ocean(paths,np.array(["2025-01-01"],dtype="datetime64[D]"),self.engine.graph["static"][:,1:])

    def test_staging(self):
        if not all((cache/f"202410{day}{hour:02}"/"source.json").exists()
                   for day in range(17,24) for hour in range(0,24,6)):
            self.skipTest("Run phase9.overlap first")
        batch,metadata = stage(self.engine,"2024-10-23",paths,cache)
        self.assertEqual(metadata["scope"],"retrospective")
        self.assertEqual(len(metadata["gfs"]),28)
        self.assertEqual(batch["x"].shape,(1,7,12225,13))
