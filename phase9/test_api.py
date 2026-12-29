import unittest
from fastapi.testclient import TestClient
from .api import app


class Replay(unittest.TestCase):
    def test_replay(self):
        with TestClient(app) as client:
            issues = client.get("/origins?fold=F1").json()["issues"]
            self.assertEqual(len(issues),115)
            params = dict(fold="F1",issue=issues[0],model="pigt_v3",lead=3,target="sst")
            for view in ("raw","adjusted"):
                result = client.get("/forecast",params=dict(**params,view=view))
                self.assertEqual(result.status_code,200)
                self.assertEqual(len(result.json()["values"]),12225)
            self.assertGreater(client.get("/health").json()["cache"]["hits"],0)
            for bad in (dict(fold="production"),dict(lead=2),dict(issue="2026-01-01")):
                self.assertEqual(client.get("/forecast",params={**params,**bad}).status_code,422)
