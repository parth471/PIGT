"""Unit tests for PIGTv2 geometry, spatial gradients, and backward pass."""
from __future__ import annotations

import numpy as np
import torch

from pigt_v2 import PIGTv2, build_edge_geometry


def main() -> None:
    torch.manual_seed(0)
    b, t, n, f = 2, 7, 64, 14
    lat = np.linspace(10.0, 18.0, n, dtype=np.float32)
    lon = np.linspace(80.0, 88.0, n, dtype=np.float32)
    bathy = np.linspace(-1.0, 1.0, n, dtype=np.float32)

    src = np.repeat(np.arange(n), 4)
    dst = (src + np.tile([1, 2, 3, 4], n)) % n
    edge_index = torch.tensor(np.stack([src, dst], axis=0), dtype=torch.long)
    edge_attr, grad_weights = build_edge_geometry(lat, lon, bathy, edge_index)
    assert edge_attr.shape == (edge_index.shape[1], 5)
    assert grad_weights.shape == (edge_index.shape[1], 2)
    assert torch.isfinite(edge_attr).all() and torch.isfinite(grad_weights).all()

    model = PIGTv2(hidden=16, transformer_layers=1)
    x = torch.randn(b, t, n, f)
    base = torch.randn(b, n, 7)
    linear, direction = model(x, edge_index, edge_attr, grad_weights, base)

    assert linear.shape == (b, n, 7)
    assert direction.shape == (b, n, 2)
    assert torch.isfinite(linear).all() and torch.isfinite(direction).all()
    norms = torch.linalg.norm(direction, dim=-1)
    assert torch.allclose(norms, torch.ones_like(norms), atol=1e-5)

    loss = linear.square().mean() + direction.square().mean()
    loss.backward()
    print("[PASS] PIGTv2 unit tests passed.")


if __name__ == "__main__":
    main()
