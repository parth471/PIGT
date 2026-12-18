"""Verify the frozen Phase 5 release without writing to its directories."""
from pathlib import Path
import tempfile
from . import phase5_temporal as t
from .phase5_publication import publish
from .phase5_queue import ROOT, OUT, read, sha, require


def replay():
    print("Verified historical and preprocessing paths", t.hashes(), flush=True)
    losses, times, manifests = t.load()
    cfg = read(OUT/"statistical_analysis_config.json")
    require(manifests == cfg["manifest_sha256"], "Completion manifest digest changed")
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        data = t.analyze(losses, times)
        t.save(data,folder)
        publish(data,folder)
        files = [p for p in folder.rglob("*") if p.is_file()]
        require(len(files)==64 and len(data)==9, "Export count")
        for path in files:
            original = OUT/path.relative_to(folder)
            if path.parent.name=="figures":
                header = {".png":b"\x89PNG",".pdf":b"%PDF",".svg":b"<?xml"}[path.suffix]
                for f in (original,path):
                    require(f.stat().st_size>5000 and f.read_bytes().startswith(header),str(f))
            else:
                require(sha(path)==sha(original),"Replay mismatch "+str(original))
        print("18 manifests, 360 exports, 9 analysis CSVs, 27 tables, index and 27 figures verified")


def verify():
    manifest = read(OUT/"reproducibility_manifest.json")
    paths = set((OUT/"publication_allowlist.txt").read_text(encoding="utf8").splitlines())
    records = manifest["publication"]
    require(paths == {r["path"] for r in records} |
            {(OUT/"reproducibility_manifest.json").relative_to(ROOT).as_posix()}, "Allowlist")
    for row in records+manifest["external"]+manifest["dependencies"]:
        f = ROOT/row["path"]
        require(f.stat().st_size==row["bytes"] and sha(f)==row["sha256"],str(f))
    replay()


if __name__=="__main__":
    verify()
