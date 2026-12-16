"""Queue Phase 3 on macOS. Each model and seed runs in an isolated process."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import pickle
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results/phase3_baselines"
NAMES = ("gru", "dlinear", "stgcn")
SEEDS = (7, 21, 42)


def save(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def worker(name, seed, folder):
    import numpy as np
    import torch
    from phase3_baselines import MODELS
    import train_pigt_v2 as trainer
    from evaluate_pigt_v2 import predict_normalized, forecast_metrics
    from train_improved_pigt import prepare_x, make_persistence

    if trainer.DEVICE.type != "mps" or not torch.backends.mps.is_available():
        raise RuntimeError("Phase 3 requires access to the Mac GPU")
    trained = folder / "trained.json"
    if not trained.exists():
        trainer.main(baseline=MODELS[name])
        save(trained, {"model": name, "seed": seed})
    ck = torch.load(trainer.OUT, map_location="cpu", weights_only=True)
    cfg = ck["experiment_config"]
    if cfg["seed"] != seed or cfg["arch"] != MODELS[name].__name__:
        raise ValueError("Mismatched checkpoint")
    model = MODELS[name]().eval()
    model.load_state_dict(ck["model_state_dict"])
    torch.set_num_threads(4)
    with (trainer.DATA / "feature_scaler.pkl").open("rb") as f:
        bundle = pickle.load(f)
    for split in ("val", "test"):
        x = np.load(trainer.DATA / f"X_{split}.npy", mmap_mode="r")
        y = np.load(trainer.DATA / f"Y_{split}.npy", mmap_mode="r")
        pred = predict_normalized(model, ck, x, bundle)
        if not np.isfinite(pred).all():
            raise ValueError("Nonfinite forecast")
        save(folder / f"{split}.json", forecast_metrics(pred, y, bundle))
    edges = torch.load(trainer.GRAPH, map_location="cpu", weights_only=True)["edge_index"]
    xb = torch.from_numpy(x[:1].copy())
    base = make_persistence(xb, bundle["features"], ck["linear_target_mean"], ck["linear_target_std"])
    prepared = prepare_x(xb, bundle["features"])
    timings = []
    with torch.inference_mode():
        for _ in range(23):
            start = time.perf_counter()
            model(prepared, edges, None, None, base)
            timings.append(1000 * (time.perf_counter() - start))
    history = json.loads(trainer.LOG.read_text())["history"]
    save(folder / "done.json", dict(model=name, seed=seed, best_epoch=ck["epoch"],
         epochs=len(history), parameters=cfg["parameters"], cpu_ms=float(np.median(timings[3:])),
         training_seconds=sum(r["seconds"] for r in history)))


def summarize():
    import pandas as pd
    rows, timing = [], []
    for marker in sorted(OUT.glob("experiments/*/seed_*/done.json")):
        run = json.loads(marker.read_text())
        timing.append(run)
        for split in ("val", "test"):
            data = json.loads((marker.parent / f"{split}.json").read_text())
            for target, metrics in data.items():
                rows.append(dict(model=run["model"], seed=run["seed"], split=split,
                                 target=target, **metrics))
    if not rows:
        return
    dest = OUT / "comparisons"
    dest.mkdir(exist_ok=True)
    pd.DataFrame(timing).to_csv(dest / "runtime.csv", index=False)
    frame = pd.DataFrame(rows)
    frame.to_csv(dest / "per_seed.csv", index=False)
    ref = pd.read_csv(ROOT / "results/phase2_pigt_v3/scores.csv")
    previous = pd.read_csv(ROOT / "results/phase1_ablations/comparisons/per_seed_metrics.csv")
    paired = previous[previous.variant.isin(["full", "no_skip"])].copy()
    paired["model"] = paired.variant.map({"full": "v2", "no_skip": "v3"})
    summary = pd.concat([frame, paired]).groupby(["split", "model", "target"]).agg(
        seeds=("seed", "size"), mae=("mae", "mean"), mae_sd=("mae", "std"),
        rmse=("rmse", "mean"), rmse_sd=("rmse", "std"), r2=("r2", "mean")).reset_index()
    extra = ref[ref.model.isin(["Persistence", "Ridge", "v2-hybrid", "v3-ensemble", "v3-ensemble-hybrid"])]
    combined = pd.concat([summary, extra], ignore_index=True)
    combined.to_csv(dest / "model_comparison.csv", index=False)
    base = ref[ref.model == "Persistence"][["split", "target", "mae"]].rename(columns={"mae": "base"})
    scores = combined.merge(base, on=["split", "target"], validate="many_to_one")
    scores["skill_pct"] = 100 * (1 - scores.mae / scores.base)
    scores.groupby(["split", "model"]).skill_pct.mean().to_csv(dest / "skill.csv")


def queue():
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "queue.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        failures = []
        for seed in SEEDS:
            for name in NAMES:
                folder = OUT / "experiments" / name / f"seed_{seed:02d}"
                folder.mkdir(parents=True, exist_ok=True)
                if (folder / "done.json").exists():
                    continue
                env = {k: v for k, v in os.environ.items() if not k.startswith("PIGT_")}
                env.update(PIGT_SEED=str(seed), PIGT_V2_DEVICE="mps", OMP_NUM_THREADS="4",
                           PYTORCH_ENABLE_MPS_FALLBACK="1", PIGT_V2_OVERWRITE="1",
                           PIGT_V2_CHECKPOINT=str(folder / "best.pt"), PIGT_V2_LOG=str(folder / "history.json"))
                print(time.ctime(), "Starting", name, seed, flush=True)
                with (folder / "run.log").open("a") as log:
                    result = subprocess.run([sys.executable, "-u", __file__, "--worker", name, str(seed)],
                                            env=env, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
                if result.returncode:
                    failures.append((name, seed))
                    print("Failed", name, seed, flush=True)
                else:
                    print("Completed", name, seed, flush=True)
                    summarize()
        summarize()
        if failures:
            raise SystemExit(f"Failed runs: {failures}")
        print(time.ctime(), "All nine runs complete", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", nargs=2, help=argparse.SUPPRESS)
    parser.add_argument("--detach", action="store_true")
    args = parser.parse_args()
    if args.worker:
        name, seed = args.worker
        if name not in NAMES or int(seed) not in SEEDS or os.environ.get("PIGT_SEED") != seed:
            parser.error("Use the queue to launch workers")
        worker(name, int(seed), OUT / "experiments" / name / f"seed_{int(seed):02d}")
    elif args.detach:
        OUT.mkdir(parents=True, exist_ok=True)
        with (OUT / "queue.log").open("a") as log:
            proc = subprocess.Popen(["/usr/bin/caffeinate", "-i", sys.executable, "-u", __file__],
                                    cwd=ROOT, stdin=subprocess.DEVNULL, stdout=log,
                                    stderr=subprocess.STDOUT, start_new_session=True)
        print("Launched Phase 3", proc.pid)
    else:
        queue()
