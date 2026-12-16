"""Run the paired v2 ablation matrix sequentially, resuming at run boundaries."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results/phase1_ablations"
VARIANTS = {
    "full": {},
    "no_messages": {"PIGT_USE_GRAPH": "0"},
    "no_gradients": {"PIGT_USE_GRADIENTS": "0"},
    "no_spatial": {"PIGT_USE_GRAPH": "0", "PIGT_USE_GRADIENTS": "0"},
    "no_skip": {"PIGT_USE_SKIP": "0"},
    "no_balance": {"PIGT_BALANCED": "0"},
    "no_penalty": {"PIGT_PHYSICS_WEIGHT": "0"},
}
FOLDERS = {
    "full": "01_full_pigt_v2",
    "no_messages": "02_without_message_passing",
    "no_gradients": "03_without_spatial_gradients",
    "no_spatial": "04_without_spatial_exchange",
    "no_skip": "05_without_linear_skip",
    "no_balance": "06_without_loss_balancing",
    "no_penalty": "07_without_physics_penalty",
}
SEEDS = (7, 21, 42)


def summarize():
    rows = []
    for marker in sorted(OUT.glob("experiments/*/seed_*/done.json")):
        run = json.loads(marker.read_text())
        for split in ("val", "test"):
            metrics = json.loads((marker.parent / f"{split}.json").read_text())
            for target, values in metrics["per_target_metrics"].items():
                rows.append({**run, "split": split, "target": target, **values})
    if not rows:
        return
    df = pd.DataFrame(rows)
    keys = ["seed", "split", "target"]
    full = df.loc[df.variant == "full", keys + ["mae"]].rename(columns={"mae": "full_mae"})
    df = df.merge(full, on=keys, validate="many_to_one")
    df["delta_mae"] = df.mae - df.full_mae
    df.to_csv(OUT / "comparisons/per_seed_metrics.csv", index=False)
    summary = df.groupby(["split", "target", "variant"]).agg(
        seeds=("seed", "size"), mae=("mae", "mean"), mae_sd=("mae", "std"),
        rmse=("rmse", "mean"), delta_mae=("delta_mae", "mean"),
        delta_sd=("delta_mae", "std"))
    summary.to_csv(OUT / "comparisons/ablation_summary.csv")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="mps")
    args = parser.parse_args()
    (OUT / "comparisons").mkdir(parents=True, exist_ok=True)
    env = {k: v for k, v in os.environ.items() if not k.startswith("PIGT_")}
    env.update(PIGT_V2_DEVICE=args.device, PIGT_METRICS_ONLY="1", OMP_NUM_THREADS="4")
    for seed in SEEDS:
        for variant, flags in VARIANTS.items():
            name = f"phase1_{seed}_{variant}"
            folder = OUT / "experiments" / FOLDERS[variant] / f"seed_{seed:02d}"
            folder.mkdir(parents=True, exist_ok=True)
            done = folder / "done.json"
            if done.exists():
                if json.loads(done.read_text())["device"] != args.device:
                    raise ValueError("Cannot mix devices in the same study")
                continue
            print("Starting", name, flush=True)
            checkpoint = folder / f"{name}.pt"
            history = folder / "history.json"
            settings = dict(env, **flags, PIGT_SEED=str(seed), PIGT_V2_CHECKPOINT=str(checkpoint),
                            PIGT_V2_LOG=str(history), PIGT_V2_OVERWRITE="1")
            with (folder / "run.log").open("a") as log:
                def execute(script):
                    subprocess.run([sys.executable, "-u", f"src/models/{script}.py"], cwd=ROOT,
                                   env=settings, stdout=log, stderr=subprocess.STDOUT, check=True)

                if not (folder / "trained.json").exists():
                    execute("train_pigt_v2")
                    (folder / "trained.json").write_text(json.dumps({"device": args.device}))
                elif json.loads((folder / "trained.json").read_text())["device"] != args.device:
                    raise ValueError("Training device mismatch")
                for split in ("val", "test"):
                    settings["PIGT_EVAL_SPLIT"] = split
                    execute("evaluate_pigt_v2")
                    (ROOT / f"results/evaluation/{name}_{split}_metrics.json").replace(folder / f"{split}.json")
            hist = json.loads(history.read_text())["history"]
            best = min(hist, key=lambda row: row["validation"]["loss"])
            done.write_text(json.dumps(dict(variant=variant, seed=seed, device=args.device,
                                            epochs=len(hist), best_epoch=best["epoch"],
                                            seconds=sum(r["seconds"] for r in hist)), indent=2))
            (folder / "trained.json").unlink(missing_ok=True)
            summarize()
            print("Completed", name, flush=True)
    summarize()


if __name__ == "__main__":
    main()
