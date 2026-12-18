"""Read-only final Phase 6 scientific and publication verification."""
import json
import subprocess
from pathlib import Path
from . import phase6_audit as audit
from . import phase6_visualize as viz
from . import phase6_spatial as spatial
from . import phase6_extremes as extremes
from . import phase6_resolution as resolution
from . import phase6_reliability as reliability
from . import phase5_queue as q
from . import phase5_pigt_queue as p
from .phase5_queue import ROOT, OUT, read, sha, require

DEST = ROOT / "results/phase6_spatial_extremes"
BASE = "0157f4741c9e76b17d46e7038ea140a1aa4f109d"

def _verify_phase5_runs():
    cfg = p.plan()
    refs = p.references(cfg)
    inv = read(DEST / "scientific_artifact_inventory.json")
    require(len(inv["experiments"]) == 18, "Expected 18 Phase 5 experiments")
    files = 0
    for run in inv["experiments"]:
        fold, model = run["fold"], run["model"]
        folder = ROOT / run["path"]
        if model == p.MODEL:
            record = p.verify(folder, fold, refs[fold])
        else:
            record = q.verify(folder, fold, model)
        require(sha(folder / "complete.json") == run["completion_sha256"], "Completion digest " + str(folder))
        require(len(record["files"]) == len(run["files"]), "Manifest file count " + str(folder))
        for name, expected in run["files"].items():
            path = folder / name
            require(path.stat().st_size == expected["bytes"] and sha(path) == expected["sha256"],
                    "Scientific artifact mismatch " + str(path))
            require(record["files"].get(name) == expected["sha256"], "Experiment manifest mismatch " + str(path))
        files += len(run["files"])
    require(files == 360, "Expected 360 manifest-listed experiment artifacts")
    return {"experiments": 18, "manifest_artifacts": files}

def _verify_phase6_inventories():
    # Phase 1 scientific input audit; Phase 3/4 result arrays and output tables.
    for filename, keys in [
        ("spatial_analysis_inventory.json", ("arrays", "outputs", "inputs")),
        ("extreme_analysis_inventory.json", ("arrays", "outputs", "inputs")),
        ("statistical_analysis_inventory.json", ("inputs", "counts", "outputs")),
    ]:
        inv = read(DEST / filename)
        spatial.p.a.validate_files(sum((inv[k] for k in keys), []))
    # Frozen thresholds, event masks and fold assignments, each recorded with size and digest.
    threshold = read(DEST / "extreme_threshold_inventory.json")
    threshold_rows = []
    def collect(x):
        if isinstance(x, dict):
            if {"path", "bytes", "sha256"}.issubset(x):
                threshold_rows.append(x)
            else:
                for val in x.values(): collect(val)
        elif isinstance(x, list):
            for val in x: collect(val)
    collect(threshold)
    spatial.p.a.validate_files(threshold_rows)
    # Original 5,000-draw outputs and post hoc 50,000-draw outputs.
    reliability.verify()
    resolution.verify_original()
    hi = read(DEST / "bootstrap_resolution_sensitivity/reproducibility_inventory.json")
    spatial.p.a.validate_files(hi["original"] + hi["outputs"] + [hi["config"], hi["implementation"]])
    # M6 outputs plus M3/M4 numerical sources and historical inventories.
    viz.verify()
    vi = read(DEST / "visualization_inventory.json")
    spatial.p.a.validate_files(vi["outputs"])
    # M1 validates Phase 4/5 inventories, 23 historical audit hashes and publication parent.
    historic_counts = audit.inventories()
    require(sha(OUT / "reproducibility_manifest.json") == audit.DIGEST, "Phase 5 reproducibility manifest")
    return {"threshold_records": len(threshold_rows), "visualization_files": len(vi["outputs"]),
            "historical_inventory_records": historic_counts,
            "phase4_files": 92, "phase4_historical_audit_hashes": 23,
            "phase5_publication_paths": 143, "phase5_external_records": 424,
            "phase5_dependency_records": 118}

def verify():
    branch = subprocess.check_output(["git", "rev-parse", "--abbrev-ref", "HEAD"], cwd=ROOT, text=True).strip()
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    require(branch == "parth_phase6", "Wrong branch: " + branch)
    require(head == BASE, "Unexpected Phase 5 parent commit: " + head)
    phase5 = _verify_phase5_runs()
    inventories = _verify_phase6_inventories()
    return {"branch": branch, "head": head, "phase5_parent": BASE,
            "phase5_experiments": phase5, "inventories": inventories}

if __name__ == "__main__":
    print(json.dumps(verify(), indent=2))
