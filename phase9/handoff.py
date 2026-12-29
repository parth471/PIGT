"""Assemble a compact private handoff from pinned files and a verified build."""
import csv
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from zipfile import ZipFile, ZIP_DEFLATED
from .inventory import FILES, MANIFEST, PIN, HERE, p
from .demo import DATES, INDEX

WORK = HERE/".handoff"
FINAL = Path("PIGT_Final_Project_Handoff.zip")


def sources():
    if p.digest(MANIFEST)!=PIN:
        raise ValueError("Manifest mismatch")
    with MANIFEST.open() as stream:
        for row in csv.DictReader(stream):
            if row["purpose"] in ("inference","code"):
                path = Path(row["path"])
                if p.digest(path)!=row["sha256"]:
                    raise ValueError(path)
                yield path,path
    yield MANIFEST,MANIFEST
    for name in ("environment_cuda.txt","FINAL_REPORT.md","RELEASE.md"):
        path = p.OUT/name
        yield path,path
    hashes = json.loads(INDEX.read_text())
    for days in DATES.values():
        for day in days:
            name = Path("demo")/(day+".npy")
            if p.digest(WORK/name)!=hashes[day]:
                raise ValueError(name)
            yield WORK/name,name
    dist = HERE/"web/dist"
    yield dist/"index.html",dist/"index.html"
    bundle, = (dist/"assets").glob("index-*.js")
    if bundle.name not in (dist/"index.html").read_text(encoding="utf8"):
        raise ValueError("Build mismatch")
    yield bundle,bundle


def check(archive):
    with ZipFile(archive) as z:
        assert z.testzip() is None
        expected = dict(line.split("  ",1)[::-1] for line in z.read("SHA256SUMS.txt").decode().splitlines())
        assert len(expected)+1==len(z.namelist())
        for name,sha in expected.items():
            assert hashlib.sha256(z.read(name)).hexdigest()==sha, name
        print(len(expected),"payload hashes verified",z.read("COMMIT.txt").decode().strip())
    print(archive,archive.stat().st_size,p.digest(archive))


def build(preview):
    if preview:
        files = [HERE/name for name in FILES if (HERE/name).exists()]+[Path("README.md")]
        archive = WORK/"preview.zip"
        commit = "local preview"
    else:
        files = [Path(x) for x in (HERE/"github_publication.txt").read_text().splitlines()]
        archive = FINAL
        commit = subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip()
        for path in files:
            if subprocess.check_output(["git","show",commit+":"+path.as_posix()])!=path.read_bytes():
                raise ValueError(path)
    sums = []
    with ZipFile(archive,"x",ZIP_DEFLATED) as z:
        def add(name,b):
            sums.append(hashlib.sha256(b).hexdigest()+"  "+name)
            z.writestr(name,b)
        for source,dest in list(sources())+[(f,f) for f in files]:
            add(dest.as_posix(),source.read_bytes())
        add("COMMIT.txt",(commit+"\n").encode())
        z.writestr("SHA256SUMS.txt","\n".join(sums)+"\n")
    check(archive)
    if preview:
        with ZipFile(archive) as z:
            z.extractall(WORK/"test")


if __name__=="__main__":
    if "--check" in sys.argv:
        check(FINAL)
    else:
        build("--preview" in sys.argv)
