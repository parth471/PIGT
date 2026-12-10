"""Lazy reconstruction of training input windows when X_train.npy is absent.

Git LFS stores Y_train, X_val, Y_val, X_test, Y_test, and feature_scaler.pkl,
while X_train.npy (~2.4 GB) is excluded in .gitignore. Because X[..., :8] are
the historical target channels (with identical feature/target StandardScalers),
X[..., 8:11] are static bathymetry/lat/lon, and X[..., 11:13] are deterministic
day-of-year sin/cos values, training windows can be reconstructed identically:
  - Full 7-day windows: indices 7..548 (542 of 549 sequences, 98.7%).
  - Latest-day-only (for Graph-only use_temporal=False): indices 1..548 (548 of 549).
"""
from __future__ import annotations

import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd


class ReconstructedTrainX:
    """Array-like view providing exact training input windows X[ids]."""

    def __init__(
        self,
        data_dir: Path,
        latest_day_only: bool = False,
    ) -> None:
        self.y_train = np.load(data_dir / "Y_train.npy", mmap_mode="r")
        x_val = np.load(data_dir / "X_val.npy", mmap_mode="r")
        with open(data_dir / "feature_scaler.pkl", "rb") as f:
            bundle = pickle.load(f)
        with open(data_dir / "metadata.json", encoding="utf-8") as f:
            meta = json.load(f)

        # Verify feature and target scalers match for channels 0..7
        target_names = ["sst", "salinity", "u_current", "v_current", "swh", "wind_speed", "wind_direction", "pressure"]
        for name in target_names:
            fs = bundle["features"][name]
            ts = bundle["targets"][name]
            if not (np.allclose(fs.mean_, ts.mean_, atol=1e-7) and np.allclose(fs.scale_, ts.scale_, atol=1e-7)):
                raise ValueError(f"Feature/target scaler mismatch for {name}; cannot reconstruct directly.")

        self.latest_day_only = latest_day_only
        self.start_idx = 1 if latest_day_only else 7
        self.n_total = len(self.y_train)
        self.n_samples = self.n_total - self.start_idx
        self.n_nodes = self.y_train.shape[1]
        self.static = np.array(x_val[0, 0, :, 8:11], dtype=np.float32)

        dates = pd.date_range(meta["time_range"]["start"], meta["time_range"]["end"], freq="D")
        doy = dates.dayofyear.to_numpy(dtype=np.float64)
        s_raw = np.sin(2.0 * np.pi * doy / 365.25)
        c_raw = np.cos(2.0 * np.pi * doy / 365.25)
        s_scaler = bundle["features"]["sin_day_of_year"]
        c_scaler = bundle["features"]["cos_day_of_year"]
        self.sin_z = ((s_raw - float(s_scaler.mean_[0])) / float(s_scaler.scale_[0])).astype(np.float32)
        self.cos_z = ((c_raw - float(c_scaler.mean_[0])) / float(c_scaler.scale_[0])).astype(np.float32)
        self.history_days = int(meta.get("history_window_days", 7))
        self.shape = (self.n_samples, self.history_days, self.n_nodes, 13)

    def __len__(self) -> int:
        return self.n_samples

    def corresponding_y(self) -> np.ndarray:
        return self.y_train[self.start_idx :]

    def __getitem__(self, idx) -> np.ndarray:
        if isinstance(idx, slice):
            indices = np.arange(self.n_samples)[idx]
        else:
            indices = np.atleast_1d(np.asarray(idx, dtype=np.int64))

        out = np.empty((len(indices), self.history_days, self.n_nodes, 13), dtype=np.float32)
        out[:, :, :, 8:11] = self.static[None, None, :, :]

        for k, rel_i in enumerate(indices):
            orig_i = int(rel_i) + self.start_idx
            if self.latest_day_only:
                # Only t = -1 is exact and read by use_temporal=False
                last_day_y = self.y_train[orig_i - 1]
                out[k, :, :, :8] = last_day_y[None, :, :]
                d_idx = orig_i + self.history_days - 1
                out[k, :, :, 11] = self.sin_z[d_idx]
                out[k, :, :, 12] = self.cos_z[d_idx]
            else:
                out[k, :, :, :8] = self.y_train[orig_i - self.history_days : orig_i]
                d_start = orig_i
                for t in range(self.history_days):
                    out[k, t, :, 11] = self.sin_z[d_start + t]
                    out[k, t, :, 12] = self.cos_z[d_start + t]

        return out[0] if np.ndim(idx) == 0 else out
