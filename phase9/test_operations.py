from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone, timedelta
import tempfile
from contextlib import ExitStack
import unittest
from unittest.mock import patch
import numpy as np
from fastapi.testclient import TestClient
from .api import app, replay
from .engine import assess, screen
from .status import clock
from .ingest import validate_receipt, PRODUCTS
from .gfs import fetch


class Operations(unittest.TestCase):
    def test_clock(self):
        t = datetime(2026,12,29,18,tzinfo=timezone.utc)
        self.assertEqual(clock("2026-12-26",3,t)["status"],"stale")
        self.assertEqual(clock("2026-12-26",5,t)["remaining_hours"],30)
        self.assertIsNone(clock("2024-01-01",7)["remaining_hours"])
        with self.assertRaises(ValueError):
            clock("2026-12-26",1,t.replace(tzinfo=None))

    def test_publication(self):
        days = np.datetime64("2026-12-20")+np.arange(7)
        t = datetime(2026,12,27,tzinfo=timezone.utc)
        key = next(iter(PRODUCTS))
        record = dict(spec=dict(dataset_id=key,variables=PRODUCTS[key],dataset_version="test"),
                      kind="analysis",publication_evidence="fixture",sha256="x",
                      published=t.isoformat(),received=t.isoformat())
        validate_receipt(record,"x",days,t)
        for bad in (dict(kind="forecast"),dict(sha256="y"),dict(publication_evidence=None),
                    dict(published=(t-timedelta(seconds=1)).isoformat()),
                    dict(received=(t+timedelta(seconds=1)).isoformat())):
            with self.assertRaises(ValueError):
                validate_receipt({**record,**bad},"x",days,t)

    def test_cache_corruption(self):
        from pathlib import Path
        import json
        with tempfile.TemporaryDirectory() as folder:
            t = datetime(2024,1,1,tzinfo=timezone.utc)
            root = Path(folder)/"2024010100"
            root.mkdir()
            (root/"source.json").write_text(json.dumps(dict(u10=dict(url="wrong"))))
            with patch("phase9.gfs.urlopen") as request, self.assertRaises(ValueError):
                fetch(t,folder,download_only=True)
            request.assert_not_called()

    def test_retry(self):
        with ExitStack() as stack:
            folder = stack.enter_context(tempfile.TemporaryDirectory())
            stack.enter_context(patch("phase9.gfs.time.sleep"))
            request = stack.enter_context(patch("phase9.gfs.urlopen",side_effect=TimeoutError))
            with self.assertRaises(TimeoutError):
                fetch(datetime(2024,1,1,tzinfo=timezone.utc),folder)
            self.assertEqual(request.call_count,3)

    def test_physics(self):
        y = np.ones((1,1,12225,8))
        y[...,7] = 1000
        y[...,2:4] = -2
        self.assertFalse(any(screen(y).values()))
        with self.assertRaises(ValueError):
            screen(y[:,:,:-1])
        for j,v in [(0,100),(1,60),(7,700),(5,np.inf),(6,360)]:
            x = y.copy()
            x[...,j] = v
            self.assertEqual(assess(x)["status"],"abstain")
            self.assertFalse(x.flags.writeable)

    def test_concurrent(self):
        with TestClient(app) as client:
            for route in ("status","sources","ingestion","freshness","registry","health","docs"):
                self.assertEqual(client.get("/"+route).status_code,200)
            self.assertFalse(client.get("/status").json()["approved"])
            q = dict(fold="F1",issue="2024-01-14",lead=1,model="ridge")
            with ThreadPoolExecutor(3) as pool:
                results = list(pool.map(lambda _:client.get("/forecast",params=dict(q,target="sst")),range(3)))
            self.assertTrue(all(r.status_code==200 for r in results))
            self.assertEqual(len({r.content for r in results}),1)
            self.assertLessEqual(replay.cache_info().currsize,8)
            for route in ("diagnostics","provenance"):
                data = client.get("/"+route,params=q).json()
                self.assertEqual(data["timeline"]["status"],"historical")
                self.assertNotIn("values",data)
            self.assertEqual(client.get("/forecast?x="+"a"*513).status_code,414)
            for suffix in ("&lead=1","&anything=3"):
                self.assertEqual(client.get("/forecast?fold=F1&issue=2024-01-14&lead=1&model=ridge&target=sst"+suffix).status_code,422)
            with patch("phase9.api.device","cpu"):
                self.assertEqual(client.get("/forecast",params={**q,"model":"pigt_v3","target":"sst"}).status_code,409)
