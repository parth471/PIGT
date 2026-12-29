"""Build compact local release metadata without invoking git add or publishing."""
import csv
import hashlib
import json
from pathlib import Path
import re
from .engine import Engine, MANIFEST, MODELS, PIN, ROOT, p

HERE = Path("phase9")
OUT = HERE/"evidence"
BASE = "af32dfdaab9eab908867c9f4518bd041e6671b06"
FILES = """
.gitignore api.lock setup.ps1 demo.py handoff.py HANDOFF.md evidence/dashboard.png evidence/availability.png evidence/demo.json
.dockerignore .env.example Dockerfile compose.yaml service.lock requirements.txt
start.ps1 stop.ps1 api.py engine.py status.py serve.py ingest.py gfs.py marine.py
catalog.py collect.py study.py summarize.py reference.py recent.py inventory.py
browser_test.py sensitivity.py overlap.py sweep.py verify.py test_api.py test_engine.py
test_ingest.py test_operations.py web/.gitignore web/main.tsx web/index.html
web/browser.mjs web/package.json web/package-lock.json
README.md PROGRESS.md FINAL_REPORT.md EXECUTIVE_SUMMARY.md EXTENDED_ATMOSPHERIC_VALIDATION.md
CMEMS_ACCESS_REPORT.md FORECAST_SKILL_ASSESSMENT.md PRODUCTION_READINESS.md DEPLOYMENT.md
USER_GUIDE.md LIMITATIONS.md VERIFICATION.md BROWSER_TEST_REPORT.md LIVE_DATA_ASSESSMENT.md
evidence/aggregate.csv evidence/seasonal.csv evidence/seasonal_skill.csv evidence/seasonal_targets.csv
evidence/targets.csv evidence/skill.csv evidence/skill.svg evidence/timing.csv evidence/atmosphere.csv
evidence/physical.csv evidence/browser.txt evidence/sweep.txt evidence/registry.json
evidence/marine.json evidence/reference.json evidence/recent.json evidence/gfs.json
evidence/recent_gfs.json evidence/reproduction.json
""".split()


def verify_assets():
    e = Engine("F1","cpu")
    with MANIFEST.open() as stream:
        rows = list(csv.DictReader(stream))
    for row in rows:
        path = Path(row["path"])
        if path.stat().st_size!=int(row["bytes"]) or p.digest(path)!=row["sha256"]:
            raise ValueError(path)
    print("Verified",len(rows),"assets and manifest",PIN)
    return e.hashes


def registry(hashes):
    entries = []
    for fold in p.FOLDS:
        for model in MODELS:
            for lead in p.H:
                if lead==1:
                    file = p.source(fold,model)/"best.pt"
                elif model=="ridge":
                    file = p.OUT/fold/"ridge_coefficients.npy"
                else:
                    file = p.OUT/"train"/fold/model/str(lead)/"best.pt"
                entries.append(dict(model=model,fold=fold,lead=lead,path=file.as_posix(),
                                    sha256=hashes[file.as_posix()],
                                    scaler=hashes[(ROOT/fold/"scaler.json").as_posix()],
                                    graph=hashes[(ROOT/fold/"graph.npz").as_posix()]))
    (OUT/"registry.json").write_text(json.dumps(dict(historical=entries,production=[]),indent=1))


def inventory():
    manifest = HERE/"github_publication.txt"
    index = OUT/"inventory.csv"
    paths = sorted([HERE/name for name in FILES]+[manifest,Path("README.md")])
    manifest.write_text("\n".join(sorted(file.as_posix() for file in paths+[index]))+"\n")
    rows = []
    for path in paths:
        if path.is_symlink() or not path.resolve().is_relative_to(Path.cwd()):
            raise ValueError(path)
        content = path.read_bytes()
        if path.suffix==".png":
            if len(content)>500000 or not content.startswith(b"\x89PNG"):
                raise ValueError(path)
        elif len(content)>2000000 or b"\x00" in content or re.search(
                rb"(?i)(?:BEGIN [A-Z ]*PRIVATE KEY|ghp_[a-z0-9]{20}|https?://[^/\s]+:[^/\s]+@|X-Amz-Signature=[a-f0-9]{32}|bearer [a-z0-9._-]{18})",content):
            raise ValueError(path)
        rows.append((path.as_posix(),len(content),hashlib.sha256(content).hexdigest()))
    with index.open("w",newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["path","bytes","sha256"])
        writer.writerows(rows)
    print(len(paths)+1,"files",sum(r[1] for r in rows)+index.stat().st_size,"bytes")


if __name__=="__main__":
    import sys
    if "--verify" in sys.argv:
        registry(verify_assets())
    else:
        inventory()
