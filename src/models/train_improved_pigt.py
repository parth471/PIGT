"""Train improved PIGT without changing or overwriting legacy artifacts."""
from __future__ import annotations

import json
import os
import pickle
import random
import time
from pathlib import Path

import numpy as np
import torch

from improved_pigt import ImprovedPIGT
from reconstructed_train import ReconstructedTrainX

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "final"
GRAPH = ROOT / "data" / "graph" / "graph.pt"
OUT = ROOT / "results" / "checkpoints" / os.environ.get("PIGT_IMPROVED_CHECKPOINT", "pigt_improved_best.pt")
LOG = ROOT / "results" / "training" / os.environ.get(
    "PIGT_IMPROVED_LOG", f"{Path(os.environ.get('PIGT_IMPROVED_CHECKPOINT', 'pigt_improved_best.pt')).stem}_history.json"
)
NAMES = ["sst", "salinity", "u_current", "v_current", "swh", "wind_speed", "wind_direction", "pressure"]
LINEAR_TARGETS = [0, 1, 2, 3, 4, 5, 7]
INPUT_LINEAR = [0, 1, 2, 3, 4, 5, 7]
SEED = int(os.environ.get("PIGT_SEED", "42"))
EPOCHS = int(os.environ.get("PIGT_IMPROVED_EPOCHS", "40"))
PATIENCE = int(os.environ.get("PIGT_IMPROVED_PATIENCE", "6"))
DIR_WEIGHT = float(os.environ.get("PIGT_DIRECTION_LOSS_WEIGHT", "1.0"))
PHYSICS_WEIGHT = float(os.environ.get("PIGT_PHYSICS_WEIGHT", "0.0"))
TEMPORAL_TYPE = os.environ.get("PIGT_TEMPORAL_TYPE", "transformer")
USE_GRAPH = os.environ.get("PIGT_USE_GRAPH", "1") == "1"
USE_TEMPORAL = os.environ.get("PIGT_USE_TEMPORAL", "1") == "1"
BATCH = int(os.environ.get("PIGT_IMPROVED_BATCH_SIZE", "1"))
MAX_TRAIN = int(os.environ.get("PIGT_IMPROVED_MAX_TRAIN_SAMPLES", "0")) or None
MAX_VAL = int(os.environ.get("PIGT_IMPROVED_MAX_VAL_SAMPLES", "0")) or None
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def seed_everything():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.use_deterministic_algorithms(True)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)


def prepare_x(x, feature_scalers):
    """Replace the standardized degree input with its circular embedding."""
    angle_scaler = feature_scalers["wind_direction"]
    angle = x[..., 6] * float(angle_scaler.scale_[0]) + float(angle_scaler.mean_[0])
    angle = torch.deg2rad(angle)
    return torch.cat([x[..., :6], torch.sin(angle).unsqueeze(-1), torch.cos(angle).unsqueeze(-1), x[..., 7:]], dim=-1)


def target_stats(y_train, scalers):
    means, stds = [], []
    for j in LINEAR_TARGETS:
        s = scalers[NAMES[j]]
        mean_z = float(np.mean(y_train[..., j], dtype=np.float64))
        std_z = float(np.std(y_train[..., j], dtype=np.float64))
        means.append(mean_z * float(s.scale_[0]) + float(s.mean_[0]))
        stds.append(max(std_z * float(s.scale_[0]), 1e-6))
    return np.asarray(means, np.float32), np.asarray(stds, np.float32)


def make_targets(y, scalers, mean, std):
    phys = []
    for j in range(8):
        s = scalers[NAMES[j]]
        phys.append(y[..., j] * float(s.scale_[0]) + float(s.mean_[0]))
    physical = np.stack(phys, axis=-1)
    linear = (physical[..., LINEAR_TARGETS] - mean) / std
    angle = np.deg2rad(physical[..., 6])
    circ = np.stack([np.sin(angle), np.cos(angle)], axis=-1)
    return linear.astype(np.float32), circ.astype(np.float32), physical.astype(np.float32)


def make_persistence(x, feature_scalers, mean, std):
    values = []
    for new_j, old_j in enumerate(INPUT_LINEAR):
        s = feature_scalers[NAMES[old_j]]
        physical = x[:, -1, :, old_j] * float(s.scale_[0]) + float(s.mean_[0])
        values.append((physical - mean[new_j]) / std[new_j])
    return torch.stack(values, dim=-1)


def run_epoch(model, optimizer, X, Y, edge_index, feature_scalers, target_scalers, mean, std, train, max_samples=None):
    if train:
        model.train()
    else:
        model.eval()
    n = min(len(X), max_samples or len(X))
    order = np.random.permutation(n) if train else np.arange(n)
    totals = {key: 0.0 for key in ("loss", "data_loss", "physics_loss", "physical_violation_fraction")}
    count = 0
    for start in range(0, n, BATCH):
        ids = order[start:start + BATCH]
        xb = torch.from_numpy(np.array(X[ids], copy=True)).to(DEVICE)
        ylin, ycirc, _ = make_targets(np.array(Y[ids], copy=True), target_scalers, mean, std)
        ylin = torch.from_numpy(ylin).to(DEVICE)
        ycirc = torch.from_numpy(ycirc).to(DEVICE)
        x_model = prepare_x(xb, feature_scalers)
        base = make_persistence(xb, feature_scalers, mean, std)
        with torch.set_grad_enabled(train):
            linear, direction = model(x_model, edge_index, base)
            linear_loss = ((linear - ylin) ** 2).mean()
            # Half squared chord distance is 1-cos(delta); average the two
            # components so direction receives one target's weight.
            direction_loss = 0.5 * ((direction - ycirc) ** 2).sum(-1).mean()
            data_loss = (7.0 * linear_loss + DIR_WEIGHT * direction_loss) / (7.0 + DIR_WEIGHT)
            # Non-negativity is a hard physical property of significant wave
            # height and wind speed. Scale violations by each training std.
            positive_channels = [4, 5]  # SWH, wind speed in LINEAR_TARGETS
            phys_scale = torch.as_tensor(std[positive_channels], device=DEVICE, dtype=linear.dtype)
            physical_positive = linear[..., positive_channels] * phys_scale + torch.as_tensor(
                mean[positive_channels], device=DEVICE, dtype=linear.dtype
            )
            violations = torch.relu(-physical_positive) / phys_scale
            physics_loss = violations.square().mean()
            violation_fraction = (physical_positive < 0).float().mean()
            loss = data_loss + PHYSICS_WEIGHT * physics_loss
            if train:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
        for key, value in (("loss", loss), ("data_loss", data_loss), ("physics_loss", physics_loss), ("physical_violation_fraction", violation_fraction)):
            totals[key] += float(value.detach()) * len(ids)
        count += len(ids)
    return {key: value / max(count, 1) for key, value in totals.items()}


def main():
    seed_everything()
    torch.set_num_threads(min(8, torch.get_num_threads()))
    with open(DATA / "feature_scaler.pkl", "rb") as f:
        bundle = pickle.load(f)
    fs, ts = bundle["features"], bundle["targets"]
    Ytr_full = np.load(DATA / "Y_train.npy", mmap_mode="r")
    mean, std = target_stats(Ytr_full, ts)  # strict training-target-only fit
    x_train_path = DATA / "X_train.npy"
    if x_train_path.exists():
        Xtr = np.load(x_train_path, mmap_mode="r")
        Ytr = Ytr_full
    else:
        print("X_train.npy not present locally; reconstructing exact windows from Y_train.npy + X_val.npy[0].")
        Xtr = ReconstructedTrainX(DATA, latest_day_only=(not USE_TEMPORAL))
        Ytr = Xtr.corresponding_y()
    Xv = np.load(DATA / "X_val.npy", mmap_mode="r")
    Yv = np.load(DATA / "Y_val.npy", mmap_mode="r")
    if MAX_TRAIN:
        Xtr, Ytr = Xtr[:MAX_TRAIN], Ytr[:MAX_TRAIN]
    if MAX_VAL:
        Xv, Yv = Xv[:MAX_VAL], Yv[:MAX_VAL]
    graph = torch.load(GRAPH, map_location="cpu", weights_only=True)
    if graph["num_nodes"] != Xtr.shape[2] or graph["edge_index"].min() < 0 or graph["edge_index"].max() >= graph["num_nodes"]:
        raise ValueError("Graph node indexing does not match the arrays")
    edge_index = graph["edge_index"].to(DEVICE)
    model = ImprovedPIGT(temporal_type=TEMPORAL_TYPE, use_graph=USE_GRAPH, use_temporal=USE_TEMPORAL).to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(os.environ.get("PIGT_IMPROVED_LR", "0.001")), weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=2, min_lr=1e-5)
    best, stale, history = float("inf"), 0, []
    OUT.parent.mkdir(parents=True, exist_ok=True)
    LOG.parent.mkdir(parents=True, exist_ok=True)
    resume = os.environ.get("PIGT_IMPROVED_RESUME", "0") == "1"
    if OUT.exists() and not resume:
        raise FileExistsError(f"Refusing to overwrite checkpoint {OUT}")
    start_epoch = 1
    if resume:
        state = torch.load(OUT, map_location=DEVICE, weights_only=True)
        model.load_state_dict(state["model_state_dict"])
        optimizer.load_state_dict(state["optimizer_state_dict"])
        if "scheduler_state_dict" in state:
            scheduler.load_state_dict(state["scheduler_state_dict"])
        expected_config = {"temporal_type": TEMPORAL_TYPE, "use_graph": USE_GRAPH, "use_temporal": USE_TEMPORAL, "physics_weight": PHYSICS_WEIGHT}
        if state.get("experiment_config") != expected_config:
            raise ValueError(f"Resume config mismatch: saved {state.get('experiment_config')} vs requested {expected_config}")
        best = float(state["val_loss"])
        start_epoch = int(state["epoch"]) + 1
        if LOG.exists():
            history = json.load(open(LOG, encoding="utf-8"))["history"]
        print(f"Resuming from epoch {start_epoch}; best validation loss {best:.6f}")
    for epoch in range(start_epoch, EPOCHS + 1):
        tic = time.time()
        tr = run_epoch(model, optimizer, Xtr, Ytr, edge_index, fs, ts, mean, std, True)
        va = run_epoch(model, optimizer, Xv, Yv, edge_index, fs, ts, mean, std, False)
        scheduler.step(va["loss"])
        row = {"epoch": epoch, "train": tr, "validation": va, "lr": optimizer.param_groups[0]["lr"], "seconds": time.time() - tic}
        history.append(row)
        print(json.dumps(row), flush=True)
        with open(LOG, "w", encoding="utf-8") as f:
            json.dump({"seed": SEED, "device": str(DEVICE), "train_samples": len(Xtr), "validation_samples": len(Xv), "experiment_config": {"temporal_type": TEMPORAL_TYPE, "use_graph": USE_GRAPH, "use_temporal": USE_TEMPORAL, "physics_weight": PHYSICS_WEIGHT}, "history": history}, f, indent=2)
        if va["loss"] < best:
            best, stale = va["loss"], 0
            torch.save({"model_state_dict": model.state_dict(), "optimizer_state_dict": optimizer.state_dict(), "scheduler_state_dict": scheduler.state_dict(), "epoch": epoch,
                        "train_metrics": tr, "validation_metrics": va, "train_loss": tr["loss"], "val_loss": va["loss"], "linear_target_mean": torch.from_numpy(mean.copy()), "linear_target_std": torch.from_numpy(std.copy()),
                        "feature_order": ["sst", "salinity", "u_current", "v_current", "swh", "wind_speed", "wind_direction_sin", "wind_direction_cos", "pressure", "bathymetry", "latitude", "longitude", "sin_day_of_year", "cos_day_of_year"],
                        "target_order": NAMES, "experiment_config": {"temporal_type": TEMPORAL_TYPE, "use_graph": USE_GRAPH, "use_temporal": USE_TEMPORAL, "physics_weight": PHYSICS_WEIGHT},
                        "config": {"hidden": 32, "dropout": 0.1, "seed": SEED, "training_samples": len(Xtr), "validation_samples": len(Xv), "batch_size": BATCH, "direction_loss_weight": DIR_WEIGHT, "direction_loss": "1-cos(delta), from half squared unit-circle chord distance", "physics_loss": "scaled non-negativity penalty for SWH and wind speed; no PDE residual"}}, OUT)
        else:
            stale += 1
        if stale >= PATIENCE:
            print(f"Early stopping after epoch {epoch}; best validation loss {best:.6f}")
            break
    print(f"Best checkpoint: {OUT}; history: {LOG}")


if __name__ == "__main__":
    main()
