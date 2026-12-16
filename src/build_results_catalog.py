"""Build a portable, read-only view of saved forecasts using only the standard library."""
import argparse
import csv
import hashlib
import io
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory

RESULTS = Path(__file__).resolve().parents[1] / "results"
CATALOG = RESULTS / "catalog"
PHASE3 = "phase3_baselines/comparisons/"
PHASE2 = "phase2_pigt_v3/"
PHASE1 = "phase1_ablations/comparisons/"
MODELS = {
    "Persistence": "persistence", "Ridge": "ridge", "dlinear": "dlinear",
    "gru": "gru", "stgcn": "stgcn", "v2": "pigt_v2", "v3": "pigt_v3",
    "v2-hybrid": "pigt_v2_ridge_seed_42", "v3-ensemble": "pigt_v3_ensemble",
    "v3-ensemble-hybrid": "pigt_v3_ensemble_ridge",
}
SPLITS = {"val": "validation", "test": "historical_test"}
TARGETS = ("sst", "salinity", "u_current", "v_current", "swh", "wind_speed",
           "wind_direction", "pressure")
SEEDS = ("7", "21", "42")


def build(out):
    sources = {}

    def read(path):
        data = (RESULTS / path).read_bytes()
        sources[path] = hashlib.sha256(data).hexdigest()
        return data.decode("utf-8")

    def rows(path):
        return list(csv.DictReader(io.StringIO(read(path))))

    def write(path, data):
        dest = out / path
        dest.parent.mkdir(parents=True, exist_ok=True)
        with dest.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(data[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(data)

    scores = rows(PHASE3 + "model_comparison.csv")
    by_key = {(r["model"], r["split"], r["target"]): r for r in scores}
    expected = {(m, s, t) for m in MODELS for s in SPLITS for t in TARGETS}
    if set(by_key) != expected or len(scores) != len(expected):
        raise ValueError("Expected one score per model, split and target")
    seeds = rows(PHASE3 + "per_seed.csv")
    units = {r["target"]: r["units"] for r in seeds}
    ablations = rows(PHASE1 + "per_seed_metrics.csv")
    for variant, model in (("full", "v2"), ("no_skip", "v3")):
        seeds.extend(dict(r, model=model) for r in ablations if r["variant"] == variant)
    for model in ("gru", "dlinear", "stgcn", "v2", "v3"):
        per_model = [r for r in seeds if r["model"] == model]
        for split in SPLITS:
            for target in TARGETS:
                group = [r for r in per_model if r["split"] == split and r["target"] == target]
                if sorted(r["seed"] for r in group) != sorted(SEEDS):
                    raise ValueError(f"Incomplete seeds for {model} {split} {target}")
                for metric in ("mae", "rmse"):
                    mean = sum(float(r[metric]) for r in group) / len(SEEDS)
                    if not math.isclose(mean, float(by_key[model, split, target][metric])):
                        raise ValueError(f"Stale {model} {metric} summary")
        fields = ("seed", "split", "target", "units", "mae", "rmse", "r2", "correlation")
        write(f"models/{MODELS[model]}/per_seed_metrics.csv",
              [{k: r[k] for k in fields} for r in per_model])

    skill = {(r["model"], r["split"]): r["skill_pct"] for r in rows(PHASE3 + "skill.csv")}
    summary = []
    for model, name in MODELS.items():
        record = {"model": name}
        for split, label in SPLITS.items():
            metrics = [dict(by_key[model, split, t], units=units[t]) for t in TARGETS]
            write(f"models/{name}/{label}_metrics.csv", metrics)
            gain = sum(1 - float(r["mae"]) / float(by_key["Persistence", split, r["target"]]["mae"])
                       for r in metrics) * 100 / len(TARGETS)
            if not math.isclose(gain, float(skill[model, split]), abs_tol=1e-9):
                raise ValueError(f"Stale skill for {model} {split}")
            record[label + "_skill_pct"] = skill[model, split]
        summary.append(record)
    write("comparisons/skill_vs_persistence.csv", summary)
    for split, label in SPLITS.items():
        for metric in ("mae", "rmse"):
            write(f"comparisons/{label}_{metric}.csv", [
                dict(target=t, units=units[t], **{name: by_key[m, split, t][metric]
                                                 for m, name in MODELS.items()}) for t in TARGETS])

    for path, source in {
        "comparisons/pigt_v2_ablations": PHASE1 + "ablation_summary",
        "comparisons/pigt_v3_paired_intervals": PHASE2 + "intervals",
        "comparisons/baseline_runtime": PHASE3 + "runtime",
        "models/pigt_v2_ridge_seed_42/blend_weights": "research/weights",
    }.items():
        write(path + ".csv", rows(source + ".csv"))
    weights = rows(PHASE2 + "weights.csv")
    phase2 = rows(PHASE2 + "scores.csv")
    for suffix in (*SEEDS, "ensemble"):
        name = "pigt_v3_ensemble_ridge" if suffix == "ensemble" else f"pigt_v3_ridge_seed_{int(suffix):02d}"
        write(f"models/{name}/blend_weights.csv", [r for r in weights if r["model"] == f"v3-{suffix}"])
        if suffix != "ensemble":
            for split, label in SPLITS.items():
                write(f"models/{name}/{label}_metrics.csv",
                      [dict(r, units=units[r["target"]]) for r in phase2
                       if r["model"] == f"v3-{suffix}-hybrid" and r["split"] == split])
    for variant in sorted({r["variant"] for r in ablations} - {"full", "no_skip"}):
        write(f"models/ablations/{variant}/per_seed_metrics.csv",
              [r for r in ablations if r["variant"] == variant])

    # Preserve original JSON metric definitions, including preliminary circular errors.
    def legacy(name, split, data):
        dest = out / "models/earlier_runs" / name / (SPLITS[split] + "_metrics.json")
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes((json.dumps(data, indent=2, allow_nan=False) + "\n").encode())

    for file in sorted((RESULTS / "evaluation").glob("*_metrics.json")):
        data = json.loads(read(file.relative_to(RESULTS).as_posix()))
        name = file.stem.removesuffix("_metrics").removesuffix("_" + data["split"])
        legacy(name, data["split"], data)
    for path in ("diagnostics/test_comparison.json", "diagnostics/validation/val_comparison.json"):
        data = json.loads(read(path))
        for name in ("seven_day_mean", "training_climatology"):
            legacy(name, data["split"], data["targets"][name])
    write("source_checksums.csv", [{"relative_to_results": p, "sha256": h}
                                   for p, h in sorted(sources.items())])


def contents(root):
    return {p.relative_to(root): p.read_bytes() for p in root.rglob("*") if p.is_file()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Verify without writing to the catalog")
    args = parser.parse_args()
    with TemporaryDirectory() as temp:
        build(Path(temp))
        expected = contents(Path(temp))
        actual = contents(CATALOG)
        extra = actual.keys() - expected.keys()
        if extra:
            raise SystemExit(f"Review unexpected catalog files before rebuilding: {sorted(extra)}")
        if args.check and actual != expected:
            raise SystemExit("Catalog missing or outdated. Run without --check to refresh.")
        if not args.check:
            for path, data in expected.items():
                dest = CATALOG / path
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(data)
        print("Verified" if args.check else "Generated", len(expected), "catalog files")
