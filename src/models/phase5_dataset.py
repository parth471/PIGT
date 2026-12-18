"""Read-only, spawn-safe Phase 5 dataset. Item shapes are [7,N,13] and [N,8]."""
import csv
import json
import numpy as np

from .phase5_raw import CACHE, OUT, START, check, digest
from .phase5_split_design import windows


def manifest():
    with (OUT/"fold_windows.csv").open(newline="", encoding="utf8") as stream:
        rows = list(csv.DictReader(stream))
    check(rows == [{k:str(v) for k,v in r.items()} for r in windows()], "Window manifest mismatch")
    return rows


def transform(values, stats, inverse=False):
    offset, scale = (np.asarray(stats[k]) for k in ("offset", "scale"))
    result = values*scale + offset if inverse else (values-offset)/scale
    return result.astype("f4")


def circular_inputs(x):
    """Expand only at the model adapter, never in the stored 13-channel schema."""
    radians = np.deg2rad(x[...,6:7])
    return np.concatenate([x[...,:6], np.sin(radians), np.cos(radians), x[...,7:]], axis=-1)


def circular_targets(y):
    """Seven standardized linear outputs followed by the direction unit pair."""
    radians = np.deg2rad(y[...,6:7])
    return np.concatenate([y[...,:6], y[...,7:8], np.sin(radians), np.cos(radians)], axis=-1)


def history(raw, ids, age, means, t):
    check(7 <= t < len(raw), "Invalid target day")
    x = raw[t-7:t, ids, :].copy()
    code = age[t-7:t]
    missing = ~np.isfinite(x)
    check(np.array_equal(missing, code != 0), "Missingness metadata mismatch")
    d, n, c = np.nonzero(missing)
    method = code[d,n,c]
    carry = method <= 7
    source = t-7+d[carry]-method[carry].astype(int)
    check(np.all(source >= 0), "Invalid lookback")
    x[d[carry], n[carry], c[carry]] = raw[source, ids[n[carry]], c[carry]]
    cold = method == 254
    x[d[cold], n[cold], c[cold]] = means[t-7+d[cold], c[cold]]
    check(np.array_equal(~np.isfinite(x), code == 255), "Invalid fill")
    return x, code


class Phase5Dataset:
    def __init__(self, fold, split, scaled=True):
        self.rows = [r for r in manifest() if r["fold"] == fold and r["split"] == split]
        check(bool(self.rows), "Unknown fold or split")
        report = json.loads((OUT/"preprocessing_manifest.json").read_text())
        check(report["wind"] == "B" and report["scope"] == "retrospective valid-time", "Wrong cache")
        for name, meta in report["files"].items():
            if "/" not in name or name.startswith(fold+"/"):
                check(digest(CACHE/name) == meta["sha256"], "Cache mismatch: "+name)
        for name, sha in report["protocol"].items():
            check(digest(OUT/name) == sha, "Protocol mismatch: "+name)
        self._open(CACHE, fold, scaled)

    def _open(self, folder, fold, scaled):
        self.folder, self.fold, self.scaled = folder, fold, scaled
        path = folder/fold
        self.stats = json.loads((path/"scaler.json").read_text())
        check(self.stats["fold"] == fold and self.stats["wind"] == "B", "Scaler mismatch")
        with np.load(path/"graph.npz") as graph:
            self.graph = dict(graph)
        self.ids = self.graph["indices"]
        self.nodes = self.graph["nodes"]
        self.nodes.flags.writeable = False
        self.raw = np.load(folder/"daily.npy", mmap_mode="r")
        self.age = np.load(path/"age.npy", mmap_mode="r")
        self.means = np.load(path/"means.npy", mmap_mode="r")
        self.usable_indices = np.load(path/"usable_days.npy")[[
            int((np.datetime64(row["target_date"])-START).astype(int)) for row in self.rows]]
        self.usable_indices = np.flatnonzero(self.usable_indices)

    def __getstate__(self):
        return {k:getattr(self,k) for k in ("rows", "folder", "fold", "scaled")}

    def __setstate__(self, state):
        self.rows = state.pop("rows")
        self._open(**state)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        if not 0 <= index < len(self):
            raise IndexError(index)
        row = self.rows[index]
        t = int((np.datetime64(row["target_date"])-START).astype(int))
        dynamic, code = history(self.raw, self.ids, self.age, self.means, t)
        x = np.empty((*dynamic.shape[:2], 13), dtype="f4")
        x[:,:,:8] = dynamic
        x[:,:,8:11] = self.graph["static"]
        x[:,:,11:] = calendar(np.arange(t-7,t))[:,None,:]
        y = self.raw[t,self.ids,:].copy()
        observed = np.isfinite(y)
        usable = (code != 255).all(axis=(0,2))
        if self.scaled:
            x = transform(x, self.stats["features"])
            y = transform(y, self.stats["targets"])
        return dict(x=x, y=y, target_date=row["target_date"], nodes=self.nodes,
                    valid_targets=observed & usable[:,None], observed_targets=observed,
                    valid_inputs=usable, original_missing=code != 0,
                    imputed=(code > 0) & (code < 255), age_code=code.copy())


def calendar(days):
    dates = START + days
    day = (dates - dates.astype("datetime64[Y]")).astype(int) + 1
    phase = 2*np.pi*day/365.25
    return np.column_stack([np.sin(phase), np.cos(phase)])
