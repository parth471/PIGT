"""Historical inference only. Run from the repository root."""
import csv
from pathlib import Path

import numpy as np
import torch
from src.models import phase8 as p

ROOT = Path("data/phase5/B")
MANIFEST = p.OUT / "transfer_manifest.csv"
PIN = "baed2b963c70d9cd74570dddb8fe64a8a70cd5aa59e4ec008f68dc9f51f71837"
UNITS = tuple(p.UNITS) + ("m", "degrees_north", "degrees_east", "1", "1")
MODELS = ("pigt_v3", "stgcn", "ridge")


def diagnostics(y):
    return {k: int(np.count_nonzero(v)) for k, v in {
        "nonfinite": ~np.isfinite(y),
        "negative_salinity": y[..., 1] < 0,
        "negative_swh": y[..., 4] < 0,
        "negative_wind": y[..., 5] < 0,
        "bad_heading": (y[..., 6] < 0) | (y[..., 6] >= 360),
        "bad_pressure": y[..., 7] <= 0,
    }.items()}


def screen(y):
    if y.shape[-2:]!=(12225,8):
        raise ValueError("Incomplete geographic field")
    return dict(**diagnostics(y),
                suspect_sst=int(((y[...,0]<-3)|(y[...,0]>45)).sum()),
                suspect_salinity=int((y[...,1]>50).sum()),
                suspect_current=int((np.abs(y[...,2:4])>10).sum()),
                suspect_wave=int((y[...,4]>40).sum()),
                suspect_wind=int((y[...,5]>120).sum()),
                suspect_pressure=int(((y[...,7]<800)|(y[...,7]>1100)).sum()))


def assess(raw):
    before = diagnostics(raw)
    if raw.ndim>=3:
        before = screen(raw)
        raw.setflags(write=False)
    if any(v for k, v in before.items() if k not in ("negative_swh", "negative_wind")):
        return dict(raw=raw, adjusted=None, before=before, after=None, status="abstain")
    adjusted = raw.copy()
    adjusted[..., 4:6] = np.maximum(adjusted[..., 4:6], 0)
    return dict(raw=raw, adjusted=adjusted, before=before, after=screen(adjusted) if raw.ndim>=3 else diagnostics(adjusted),
                status="clipped_preview" if any(before.values()) else "unchanged")


class Engine:
    def __init__(self, fold, device):
        if fold not in p.FOLDS or device not in ("cpu", "cuda"):
            raise ValueError("Explicit historical fold and cpu or cuda required")
        if device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA unavailable")
        self.fold, self.device = fold, device
        if p.digest(MANIFEST).lower() != PIN:
            raise ValueError("Unexpected transfer manifest")
        with MANIFEST.open(newline="") as stream:
            self.hashes = {r["path"]: r["sha256"] for r in csv.DictReader(stream)}
        grid = ROOT / fold
        with np.load(self.verify(grid / "graph.npz")) as graph:
            self.graph = dict(graph)
        self.nodes = self.graph["nodes"]
        self.stats = p.read(self.verify(grid / "scaler.json"))
        self.features = tuple(self.stats["features_order"])
        self.models = {}
        self.archive = None

    def verify(self, path):
        if p.digest(path) != self.hashes[path.as_posix()]:
            raise ValueError(f"Hash mismatch {path}")
        return path

    def historical(self, issues):
        days = np.asarray(issues, dtype="datetime64[D]")
        if self.archive is None:
            for path in (ROOT / "daily.npy", ROOT / self.fold / "age.npy",
                         ROOT / self.fold / "means.npy"):
                self.verify(path)
            self.archive = p.Phase5Dataset(self.fold, "outer_evaluation", scaled=False)
        if not np.isin(days, p.origins(self.archive)).all():
            raise ValueError("Outside supported historical origins")
        x = np.stack([i["x"] for i in p.frames(self.archive, days)])
        return dict(x=x, dates=days[:, None] + np.arange(-6, 1),
                    nodes=self.nodes.copy(), features=self.features, units=UNITS)

    def load(self, model, h):
        key = (model, h)
        if key in self.models:
            return self.models[key]
        if h == 1:
            folder = p.source(self.fold, model)
            path = self.verify(folder / "best.pt")
            cfg = p.read(self.verify(folder / "config.json"))
            state = p.restore(path, cfg["signature"])
            if (state["fold"], state["model"]) != (self.fold, model):
                raise ValueError("Wrong frozen model")
            weights = state["weights"]
        elif model == "ridge":
            path = self.verify(p.OUT / self.fold / "ridge_coefficients.npy")
            weights = np.hsplit(np.load(path), 3)[p.H.index(h)-1]
        else:
            folder = p.OUT / "train" / self.fold / model / str(h)
            path = self.verify(folder / "best.pt")
            record = p.read(self.verify(folder / "complete.json"))
            state = p.restore(path, record["signature"])
            if state["job"]["h"] != h or state["job"]["model"] != model:
                raise ValueError("Wrong direct model")
            weights = state["weights"]
        if model == "ridge":
            net, graph = np.asarray(weights), None
        else:
            net = p.pw.SmokeV3() if model == "pigt_v3" else p.ff.MODELS[model]()
            net.load_state_dict(weights, strict=True)
            net.to(self.device).eval()
            graph = (p.pw.graph_for(self, self.device) if model == "pigt_v3" else
                     torch.as_tensor(self.graph["edge_index"], device=self.device, dtype=torch.long))
        self.models[key] = net, graph, dict(path=path.as_posix(), sha256=self.hashes[path.as_posix()])
        return self.models[key]

    def validate(self, x, dates, nodes, features, units):
        if x.dtype != np.float32 or x.ndim != 4 or not len(x) or x.shape[1:] != (7,12225,13):
            raise ValueError("Expected float32 [batch,7,12225,13]")
        if tuple(features) != self.features or tuple(units) != UNITS or not np.array_equal(nodes, self.nodes):
            raise ValueError("Feature, unit or node mismatch")
        if (dates.dtype != np.dtype("datetime64[D]") or dates.shape != x.shape[:2]
                or np.isnat(dates).any() or not (np.diff(dates) == np.timedelta64(1,"D")).all()):
            raise ValueError("Expected consecutive UTC days")
        cal = p.calendar((dates.ravel()-p.START).astype(int)).reshape(len(x),7,1,2)
        if not (x[...,8:11] == self.graph["static"].astype("f4")).all() or not (x[...,11:] == cal.astype("f4")).all():
            raise ValueError("Static or calendar mismatch")
        if any(diagnostics(x).values()):
            raise ValueError("Invalid physical history")

    @torch.inference_mode()
    def forecast(self, model, *, x, dates, nodes, features, units, leads=p.H):
        self.validate(x, dates, nodes, features, units)
        if model not in MODELS or not leads or any(h not in p.H for h in leads):
            raise ValueError("Unsupported model or horizon")
        if any(screen(x[...,:8]).values()):
            raise ValueError("Suspect regional input")
        items = [dict(x=v, nodes=nodes) for v in x]
        values, sources = [], {}
        for h in leads:
            net, graph, sources[h] = self.load(model, h)
            if model == "pigt_v3":
                a, base = p.pw.acc.inputs(items, self.stats, self.device)
                linear, pair = net(a, *graph, base)
                y = p.physical(linear.cpu().numpy(), pair.cpu().numpy(), x[:,-1,:,6], self.stats)
            else:
                y = p.predict(model, net, graph, items, self.stats)
            values.append(y.astype("f4"))
        grid = ROOT / self.fold
        return dict(**assess(np.stack(values, axis=1)), model=model, fold=self.fold,
                    scope="historical", device="cpu" if model=="ridge" else self.device,
                    checkpoints=sources, manifest=PIN, nodes=nodes.copy(), leads=leads,
                    graph=self.hashes[(grid/"graph.npz").as_posix()],
                    scaler=self.hashes[(grid/"scaler.json").as_posix()],
                    targets=p.TARGETS, units=p.UNITS, issues=dates[:,-1].copy(),
                    valid_dates=dates[:, -1:] + leads)
