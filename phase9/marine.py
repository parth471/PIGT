"""Authenticated research snapshots only. Mixed products cannot certify analysis lineage."""
import hashlib
import json
import logging
import os
import shutil
import tempfile
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
import time

PRODUCTS = {
    "cmems_mod_glo_phy-thetao_anfc_0.083deg_P1D-m":["thetao"],
    "cmems_mod_glo_phy-so_anfc_0.083deg_P1D-m":["so"],
    "cmems_mod_glo_phy-cur_anfc_0.083deg_P1D-m":["uo","vo"],
    "cmems_mod_glo_wav_anfc_0.083deg_PT3H-i":["VHM0"],
}
ROOT = Path(os.getenv("PIGT_MARINE",Path(tempfile.gettempdir())/"pigt9marine"))


def snapshot(last, probe=False):
    logging.disable(logging.CRITICAL)
    os.environ.setdefault("COPERNICUSMARINE_HTTPS_TIMEOUT","60")
    import copernicusmarine as cm
    if not cm.login(check_credentials_valid=True):
        raise RuntimeError("Authentication failed")
    print("Authentication verified",flush=True)
    ROOT.mkdir(exist_ok=True,parents=True)
    failures = []
    for dataset,variables in PRODUCTS.items():
        if probe and variables!=["VHM0"]:
            continue
        folder = ROOT/("probe" if probe else "")/str(last)/dataset
        folder.mkdir(parents=True,exist_ok=True)
        path = folder/"input.nc"
        meta = folder/"snapshot.json"
        if meta.exists():
            if hashlib.sha256(path.read_bytes()).hexdigest()!=json.loads(meta.read_text())["sha256"]:
                raise ValueError("Cache mismatch")
            continue
        if path.exists():
            raise ValueError("Unverified cached file requires review")
        catalogue = cm.describe(dataset_id=dataset,disable_progress_bar=True)
        version, = [v.label for product in catalogue.products for d in product.datasets
                    if d.dataset_id==dataset for v in d.versions]
        spec = dict(dataset_id=dataset,dataset_version=version,variables=variables,minimum_longitude=79.9,
                    maximum_longitude=90.1,minimum_latitude=9.9,maximum_latitude=20.1,
                    start_datetime=str(last-timedelta(days=6))+"T00:00:00",
                    end_datetime=str(last)+"T21:00:00")
        if variables!=["VHM0"]:
            spec.update(minimum_depth=0,maximum_depth=1)
        for attempt in range(3):
            if shutil.disk_usage(ROOT).free<2e9 or sum(f.stat().st_size for f in ROOT.rglob("input.nc*"))>250e6:
                raise ValueError("Storage budget")
            try:
                cm.subset(**spec,output_directory=folder,output_filename=path.name,
                              disable_progress_bar=True,raise_if_updating=not probe)
                receipt = dict(probe=probe,spec=spec,received=datetime.fromtimestamp(path.stat().st_mtime,timezone.utc).isoformat(),
                               version_basis="explicit",
                               version=version,sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                               published=None,kind="unverified",toolbox=cm.__version__)
                meta.write_text(json.dumps(receipt))
                print(dataset,receipt["version"],flush=True)
                break
            except Exception as exc:
                print(dataset,type(exc).__name__,flush=True)
                if path.exists() or attempt==2:
                    failures.append(dataset)
                    break
                time.sleep(2**attempt)

    if failures:
        raise RuntimeError("Incomplete acquisition")

if __name__=="__main__":
    import sys
    try:
        snapshot(date.fromisoformat(sys.argv[1]),"--probe" in sys.argv)
    except Exception as exc:
        raise SystemExit(type(exc).__name__)
