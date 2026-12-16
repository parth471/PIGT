"""Compact no-skip PIGT. Convert the inactive Phase 1 heads without refitting."""
import argparse
from pathlib import Path

import numpy as np
import torch

from pigt_v2 import PIGTv2
from evaluate_pigt_v2 import predict_normalized
from research_audit import RESULTS, read, physical

OUT = RESULTS / "phase2_pigt_v3"
SEEDS = (7, 21, 42)


class PIGTv3(PIGTv2):
    def __init__(self):
        super().__init__(hidden=32, transformer_layers=1, use_skip=False)
        del self.linear_skip, self.dir_skip


def checkpoint(seed):
    return OUT / "checkpoints" / f"pigt_v3_seed_{seed:02d}.pt"


def convert():
    source = RESULTS / "phase1_ablations/experiments/05_without_linear_skip"
    for seed in SEEDS:
        path = source / f"seed_{seed:02d}" / f"phase1_{seed}_no_skip.pt"
        ck = torch.load(path, map_location="cpu", weights_only=True)
        cfg = ck["experiment_config"]
        if (cfg["seed"], cfg["use_skip"], cfg["use_graph"], cfg["use_gradients"],
            cfg["balanced"], cfg["physics_weight"]) != (seed, False, True, True, True, .05):
            raise ValueError(path)
        state = ck["model_state_dict"]
        for head in ("linear_skip", "dir_skip"):
            for param in ("weight", "bias"):
                del state[f"{head}.{param}"]
        model = PIGTv3()
        model.load_state_dict(state)
        cfg.update(arch="PIGTv3", source=str(path.relative_to(RESULTS)),
                   parameters=sum(p.numel() for p in model.parameters()))
        checkpoint(seed).parent.mkdir(parents=True, exist_ok=True)
        torch.save(ck, checkpoint(seed))
        print(seed, cfg["parameters"], ck["epoch"], flush=True)


def forecast(seed, x, bundle):
    ck = torch.load(checkpoint(seed), map_location="cpu", weights_only=True)
    model = PIGTv3().eval()
    model.load_state_dict(ck["model_state_dict"])
    return physical(predict_normalized(model, ck, x, bundle), bundle["targets"])


if __name__ == "__main__":
    import pickle
    from research_audit import DATA
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["convert", "val", "test"])
    args = parser.parse_args()
    if args.action == "convert":
        convert()
    else:
        with (DATA / "feature_scaler.pkl").open("rb") as f:
            bundle = pickle.load(f)
        cache = OUT / "predictions"
        cache.mkdir(exist_ok=True)
        for seed in SEEDS:
            p = forecast(seed, read("X_" + args.action), bundle)
            np.save(cache / f"{args.action}_{seed}.npy", p)
            print(args.action, seed, flush=True)
