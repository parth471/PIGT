"""Train PIGTv2 (temporal-first + linear skip + spatial gradients + anisotropic edge MPNN)."""
from __future__ import annotations

import json
import os
import pickle
import random
import time
from pathlib import Path

import numpy as np
import torch

from pigt_v2 import PIGTv2, build_edge_geometry
from reconstructed_train import ReconstructedTrainX
from train_improved_pigt import (
    INPUT_LINEAR,
    LINEAR_TARGETS,
    NAMES,
    make_persistence,
    make_targets,
    prepare_x,
    target_stats,
)

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "final"
GRAPH = ROOT / "data" / "graph" / "graph.pt"
OUT = ROOT / "results" / "checkpoints" / os.environ.get("PIGT_V2_CHECKPOINT", "pigt_v2_best.pt")
LOG = ROOT / "results" / "training" / os.environ.get(
    "PIGT_V2_LOG", f"{Path(os.environ.get('PIGT_V2_CHECKPOINT', 'pigt_v2_best.pt')).stem}_history.json"
)

SEED = int(os.environ.get("PIGT_SEED", "42"))
EPOCHS = int(os.environ.get("PIGT_V2_EPOCHS", "30"))
PATIENCE = int(os.environ.get("PIGT_V2_PATIENCE", "6"))
HIDDEN = int(os.environ.get("PIGT_V2_HIDDEN", "32"))
TRANS_LAYERS = int(os.environ.get("PIGT_V2_TRANSFORMER_LAYERS", "1"))
BATCH = int(os.environ.get("PIGT_V2_BATCH_SIZE", "4"))
LR = float(os.environ.get("PIGT_V2_LR", "0.0015"))
DIR_WEIGHT = float(os.environ.get("PIGT_DIRECTION_LOSS_WEIGHT", "1.0"))
PHYSICS_WEIGHT = float(os.environ.get("PIGT_PHYSICS_WEIGHT", "0.05"))
USE_GRAPH = os.environ.get("PIGT_USE_GRAPH", "1") == "1"
USE_GRADIENTS = os.environ.get("PIGT_USE_GRADIENTS", "1") == "1"
USE_SKIP = os.environ.get("PIGT_USE_SKIP", "1") == "1"
BALANCED = os.environ.get("PIGT_BALANCED", "1") == "1"


def select_device() -> torch.device:
    req = os.environ.get("PIGT_V2_DEVICE")
    if req:
        return torch.device(req)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


DEVICE = select_device()


def seed_everything() -> None:
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    if DEVICE.type != "mps":
        torch.use_deterministic_algorithms(True)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)


def target_delta_stds(y_train: np.ndarray, scalers: dict) -> np.ndarray:
    """Compute physical 1-day persistence-delta std on training targets only."""
    delta_stds = []
    for j in LINEAR_TARGETS:
        s = scalers[NAMES[j]]
        phys = y_train[..., j] * float(s.scale_[0]) + float(s.mean_[0])
        diff = phys[1:] - phys[:-1]
        delta_stds.append(max(float(np.std(diff, dtype=np.float64)), 1e-6))
    return np.asarray(delta_stds, dtype=np.float32)


def run_epoch(
    model: PIGTv2,
    optimizer: torch.optim.Optimizer,
    X,
    Y,
    edge_index: torch.Tensor,
    edge_attr: torch.Tensor,
    grad_weights: torch.Tensor,
    feature_scalers: dict,
    target_scalers: dict,
    mean: np.ndarray,
    std: np.ndarray,
    delta_ratio: torch.Tensor,
    train: bool,
) -> dict[str, float]:
    model.train() if train else model.eval()
    n = len(X)
    order = np.random.permutation(n) if train else np.arange(n)
    totals = {k: 0.0 for k in ("loss", "balanced_loss", "std_loss", "physics_loss")}
    count = 0

    for start in range(0, n, BATCH):
        ids = order[start : start + BATCH]
        xb = torch.from_numpy(np.array(X[ids], copy=True)).to(DEVICE)
        ylin, ycirc, _ = make_targets(np.array(Y[ids], copy=True), target_scalers, mean, std)
        ylin = torch.from_numpy(ylin).to(DEVICE)
        ycirc = torch.from_numpy(ycirc).to(DEVICE)
        x_model = prepare_x(xb, feature_scalers)
        base = make_persistence(xb, feature_scalers, mean, std)

        with torch.set_grad_enabled(train):
            linear, direction = model(x_model, edge_index, edge_attr, grad_weights, base)
            err = linear - ylin
            # Standard global-variance MSE (same scale as ImprovedPIGT logs)
            std_linear_loss = (err ** 2).mean()
            # Balanced 1-day-delta-variance MSE so slow fields (SST/Salinity) & fast fields balance
            bal_linear_loss = ((err * delta_ratio) ** 2).mean()
            direction_loss = 0.5 * ((direction - ycirc) ** 2).sum(-1).mean()

            std_data_loss = (7.0 * std_linear_loss + DIR_WEIGHT * direction_loss) / (7.0 + DIR_WEIGHT)
            bal_data_loss = (7.0 * bal_linear_loss + DIR_WEIGHT * direction_loss) / (7.0 + DIR_WEIGHT)

            positive_channels = [4, 5]  # swh, wind_speed
            phys_scale = torch.as_tensor(std[positive_channels], device=DEVICE, dtype=linear.dtype)
            physical_pos = linear[..., positive_channels] * phys_scale + torch.as_tensor(
                mean[positive_channels], device=DEVICE, dtype=linear.dtype
            )
            physics_loss = (torch.relu(-physical_pos) / phys_scale).square().mean()
            loss = (bal_data_loss if BALANCED else std_data_loss) + PHYSICS_WEIGHT * physics_loss

            if train:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()

        totals["loss"] += float(loss.detach()) * len(ids)
        totals["balanced_loss"] += float(bal_data_loss.detach()) * len(ids)
        totals["std_loss"] += float(std_data_loss.detach()) * len(ids)
        totals["physics_loss"] += float(physics_loss.detach()) * len(ids)
        count += len(ids)

    return {k: v / max(count, 1) for k, v in totals.items()}


def main(baseline=None) -> None:
    seed_everything()
    torch.set_num_threads(min(8, torch.get_num_threads()))
    with open(DATA / "feature_scaler.pkl", "rb") as f:
        bundle = pickle.load(f)
    fs, ts = bundle["features"], bundle["targets"]

    y_train_full = np.load(DATA / "Y_train.npy", mmap_mode="r")
    mean, std = target_stats(y_train_full, ts)
    delta_std = target_delta_stds(y_train_full, ts)
    delta_ratio = torch.from_numpy((std / delta_std).astype(np.float32)).view(1, 1, 7).to(DEVICE)

    x_train_path = DATA / "X_train.npy"
    if baseline is None and x_train_path.exists():
        Xtr = np.load(x_train_path, mmap_mode="r")
        Ytr = y_train_full
    else:
        print("X_train.npy absent; using exact ReconstructedTrainX (542 windows).")
        Xtr = ReconstructedTrainX(DATA, latest_day_only=False)
        Ytr = Xtr.corresponding_y()

    Xv = np.load(DATA / "X_val.npy", mmap_mode="r")
    Yv = np.load(DATA / "Y_val.npy", mmap_mode="r")

    graph = torch.load(GRAPH, map_location="cpu", weights_only=True)
    edge_index = graph["edge_index"].to(DEVICE)
    node_lat = np.load(DATA / "node_lat.npy")
    node_lon = np.load(DATA / "node_lon.npy")
    bathy_z = np.array(Xv[0, 0, :, 8], dtype=np.float32)
    edge_attr_cpu, grad_w_cpu = build_edge_geometry(node_lat, node_lon, bathy_z, graph["edge_index"])
    edge_attr = edge_attr_cpu.to(DEVICE)
    grad_weights = grad_w_cpu.to(DEVICE)

    if baseline is None:
        model = PIGTv2(
            hidden=HIDDEN,
            transformer_layers=TRANS_LAYERS,
            use_graph=USE_GRAPH,
            use_gradients=USE_GRADIENTS,
            use_skip=USE_SKIP,
        ).to(DEVICE)
    else:
        model = baseline().to(DEVICE)
    arch = type(model).__name__
    print(f"{arch} device={DEVICE} params={sum(p.numel() for p in model.parameters() if p.requires_grad)} train_samples={len(Xtr)}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=2, min_lr=1e-5)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    LOG.parent.mkdir(parents=True, exist_ok=True)
    if OUT.exists() and os.environ.get("PIGT_V2_OVERWRITE", "0") != "1":
        raise FileExistsError(f"Refusing to overwrite checkpoint {OUT}")

    config = dict(arch="PIGTv2", hidden=HIDDEN, transformer_layers=TRANS_LAYERS,
                  use_graph=USE_GRAPH, use_gradients=USE_GRADIENTS, use_skip=USE_SKIP,
                  balanced=BALANCED, physics_weight=PHYSICS_WEIGHT, seed=SEED,
                  direction_weight=DIR_WEIGHT, epochs=EPOCHS, patience=PATIENCE,
                  batch_size=BATCH, lr=LR, device=str(DEVICE), train_windows=len(Xtr))
    if baseline is not None:
        config = {k: config[k] for k in ("balanced", "physics_weight", "seed", "direction_weight",
                                         "epochs", "patience", "batch_size", "lr", "device", "train_windows")}
        config.update(arch=arch, parameters=sum(p.numel() for p in model.parameters()))
    best, stale, history = float("inf"), 0, []
    for epoch in range(1, EPOCHS + 1):
        tic = time.time()
        tr = run_epoch(model, optimizer, Xtr, Ytr, edge_index, edge_attr, grad_weights, fs, ts, mean, std, delta_ratio, True)
        va = run_epoch(model, optimizer, Xv, Yv, edge_index, edge_attr, grad_weights, fs, ts, mean, std, delta_ratio, False)
        scheduler.step(va["loss"])
        row = {"epoch": epoch, "train": tr, "validation": va, "lr": optimizer.param_groups[0]["lr"], "seconds": time.time() - tic}
        history.append(row)
        print(json.dumps(row), flush=True)
        with open(LOG, "w", encoding="utf-8") as f:
            json.dump({**config, "history": history}, f, indent=2)

        if va["loss"] < best:
            best, stale = va["loss"], 0
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "epoch": epoch,
                    "val_loss": va["loss"],
                    "val_std_loss": va["std_loss"],
                    "linear_target_mean": torch.from_numpy(mean.copy()),
                    "linear_target_std": torch.from_numpy(std.copy()),
                    "delta_std": torch.from_numpy(delta_std.copy()),
                    "experiment_config": config,
                },
                OUT,
            )
        else:
            stale += 1
        if stale >= PATIENCE:
            print(f"Early stopping after epoch {epoch}; best val loss {best:.6f}")
            break

    print(f"Best checkpoint: {OUT}; history: {LOG}")


if __name__ == "__main__":
    main()
