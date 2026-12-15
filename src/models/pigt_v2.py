"""PIGTv2: Temporal-first + Linear Skip + Gradient-Aware Anisotropic Graph Transformer."""
from __future__ import annotations

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F


def build_edge_geometry(
    node_lat: np.ndarray,
    node_lon: np.ndarray,
    bathymetry_z: np.ndarray,
    edge_index: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute physical edge geometry [E, 5] and finite-diff gradient weights [E, 2]."""
    src = edge_index[0].cpu().numpy()
    dst = edge_index[1].cpu().numpy()

    lat_s, lat_d = node_lat[src], node_lat[dst]
    lon_s, lon_d = node_lon[src], node_lon[dst]
    mean_lat_rad = np.deg2rad(0.5 * (lat_s + lat_d))

    dx = (lon_d - lon_s) * np.cos(mean_lat_rad)
    dy = lat_d - lat_s
    dist = np.maximum(np.sqrt(dx * dx + dy * dy), 1e-4)

    ux = dx / dist
    uy = dy / dist
    dist_norm = dist / np.mean(dist)
    inv_d = (1.0 / dist)
    inv_d_norm = inv_d / np.mean(inv_d)
    dbathy = bathymetry_z[dst] - bathymetry_z[src]

    edge_attr = np.stack([ux, uy, dist_norm, inv_d_norm, dbathy], axis=-1).astype(np.float32)

    # Local weighted finite-difference gradient weights along (x, y) per source node
    n_nodes = len(node_lat)
    wx = dx / (dist * dist)
    wy = dy / (dist * dist)
    # Normalize by sum of |wx| or w_norm per source node so scale is O(1/deg)
    deg_count = np.bincount(src, minlength=n_nodes).astype(np.float32)
    deg_count = np.maximum(deg_count[src], 1.0)
    # Use inverse-distance normalized directional weights: sum_j (x_j - x_i) * dx / d^2 / (k/2)
    grad_weights = np.stack([wx / (0.5 * deg_count), wy / (0.5 * deg_count)], axis=-1).astype(np.float32)

    return torch.from_numpy(edge_attr), torch.from_numpy(grad_weights)


def compute_spatial_gradients(
    state: torch.Tensor,
    edge_index: torch.Tensor,
    grad_weights: torch.Tensor,
    u_idx: int = 2,
    v_idx: int = 3,
    sst_idx: int = 0,
    sal_idx: int = 1,
    pres_idx: int = 8,
) -> torch.Tensor:
    """Compute local graph spatial gradients (dx, dy) and advection terms on latest state.

    Parameters
    ----------
    state : [B, N, C]  (14-channel prepared input at latest day t=-1)
    Returns
    -------
    phys_feats : [B, N, 10]  (d_sst/dx,dy, d_sal/dx,dy, d_pres/dx,dy, adv_sst, adv_sal, div_uv, d_ws/dx_norm)
    """
    b, n, _ = state.shape
    src, dst = edge_index[0], edge_index[1]
    # Channels: 0:sst, 1:sal, 2:u, 3:v, 4:swh, 5:ws, 8:pres
    cols = [sst_idx, sal_idx, u_idx, v_idx, 5, pres_idx]
    vals = state[..., cols]  # [B, N, 6]
    diff = vals[:, dst, :] - vals[:, src, :]  # [B, E, 6]

    # grad_x, grad_y: [B, N, 6]
    gx = torch.zeros((b, n, 6), device=state.device, dtype=state.dtype)
    gy = torch.zeros((b, n, 6), device=state.device, dtype=state.dtype)
    wx = grad_weights[:, 0].view(1, -1, 1)
    wy = grad_weights[:, 1].view(1, -1, 1)
    gx.index_add_(1, src, diff * wx)
    gy.index_add_(1, src, diff * wy)

    u = state[..., u_idx]
    v = state[..., v_idx]
    # Advection proxies: u * dT/dx + v * dT/dy, u * dS/dx + v * dS/dy
    adv_sst = u * gx[..., 0] + v * gy[..., 0]
    adv_sal = u * gx[..., 1] + v * gy[..., 1]
    # Horizontal divergence proxy: du/dx + dv/dy
    div_uv = gx[..., 2] + gy[..., 3]
    # Pressure gradient magnitude
    pres_grad_mag = torch.sqrt(gx[..., 5] ** 2 + gy[..., 5] ** 2 + 1e-8)

    return torch.stack(
        [
            gx[..., 0], gy[..., 0],   # grad SST
            gx[..., 1], gy[..., 1],   # grad Salinity
            gx[..., 5], gy[..., 5],   # grad Pressure
            adv_sst, adv_sal,         # Advection SST, Salinity
            div_uv, pres_grad_mag,    # Divergence, |grad P|
        ],
        dim=-1,
    )


class AnisotropicEdgeBlock(nn.Module):
    """Distance- & gradient-aware edge message passing with gated residual."""

    def __init__(self, hidden: int, edge_dim: int = 5, dropout: float = 0.1) -> None:
        super().__init__()
        self.msg_mlp = nn.Sequential(
            nn.Linear(hidden * 2 + edge_dim, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden),
        )
        self.edge_gate = nn.Sequential(
            nn.Linear(hidden * 2 + edge_dim, hidden),
            nn.Sigmoid(),
        )
        self.norm = nn.LayerNorm(hidden)
        self.res_scale = nn.Parameter(torch.full((1, 1, hidden), 0.1))

    def forward(self, h: torch.Tensor, edge_index: torch.Tensor, edge_attr: torch.Tensor) -> torch.Tensor:
        """h: [B, N, H], edge_index: [2, E], edge_attr: [E, edge_dim]."""
        b, n, c = h.shape
        src, dst = edge_index[0], edge_index[1]
        h_i = h[:, src, :]
        h_j = h[:, dst, :]
        edge_exp = edge_attr.unsqueeze(0).expand(b, -1, -1)
        cat = torch.cat([h_i, h_j - h_i, edge_exp], dim=-1)
        msg = self.edge_gate(cat) * self.msg_mlp(cat)

        agg = torch.zeros_like(h)
        agg.index_add_(1, src, msg)
        # Normalize by node degree (~8) for scale stability
        deg = torch.zeros((1, n, 1), device=h.device, dtype=h.dtype)
        deg.index_add_(1, src, torch.ones((1, src.numel(), 1), device=h.device, dtype=h.dtype))
        agg = agg / deg.clamp(min=1.0)
        return self.norm(h + self.res_scale * agg)


class PIGTv2(nn.Module):
    """Temporal-first + Direct Linear Skip + Physical Spatial Gradients + Edge MPNN."""

    def __init__(
        self,
        in_features: int = 14,
        phys_grad_features: int = 10,
        hidden: int = 64,
        nhead: int = 4,
        transformer_layers: int = 2,
        dropout: float = 0.1,
        max_time_steps: int = 7,
        use_graph: bool = True,
        use_gradients: bool = True,
        use_skip: bool = True,
    ) -> None:
        super().__init__()
        self.in_features = in_features
        self.hidden = hidden
        self.max_time_steps = max_time_steps
        self.use_graph = use_graph
        self.use_gradients = use_gradients
        self.use_skip = use_skip
        self.gradient_width = phys_grad_features

        # Direct linear skip from flattened 7-day local window (+ spatial gradients)
        self.linear_skip = nn.Linear(max_time_steps * in_features + phys_grad_features, 7)
        self.dir_skip = nn.Linear(max_time_steps * in_features + phys_grad_features, 2)
        nn.init.zeros_(self.linear_skip.weight)
        nn.init.zeros_(self.linear_skip.bias)
        nn.init.zeros_(self.dir_skip.weight)
        nn.init.zeros_(self.dir_skip.bias)

        # Temporal encoder per node
        self.input_proj = nn.Sequential(
            nn.Linear(in_features, hidden),
            nn.GELU(),
            nn.LayerNorm(hidden),
        )
        self.time_embedding = nn.Parameter(torch.zeros(1, max_time_steps, hidden))
        enc = nn.TransformerEncoderLayer(
            d_model=hidden,
            nhead=nhead,
            dim_feedforward=hidden * 2,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.temporal_transformer = nn.TransformerEncoder(enc, num_layers=transformer_layers)
        self.temporal_norm = nn.LayerNorm(hidden)

        # Fuse latest + mean temporal + latest spatial physical gradients
        self.spatial_fuse = nn.Sequential(
            nn.Linear(hidden * 2 + phys_grad_features, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.LayerNorm(hidden),
        )

        # Gradient-aware anisotropic spatial message passing (post-temporal)
        self.edge_block1 = AnisotropicEdgeBlock(hidden, edge_dim=5, dropout=dropout)
        self.edge_block2 = AnisotropicEdgeBlock(hidden, edge_dim=5, dropout=dropout)

        self.linear_head = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(hidden, hidden // 2),
                    nn.GELU(),
                    nn.Dropout(dropout),
                    nn.Linear(hidden // 2, 1),
                )
                for _ in range(7)
            ]
        )
        self.direction_head = nn.Sequential(
            nn.Linear(hidden, hidden // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden // 2, 2),
        )

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: torch.Tensor,
        grad_weights: torch.Tensor,
        persistence_base: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        b, t, n, f = x.shape
        if t > self.max_time_steps:
            raise ValueError(f"Expected at most {self.max_time_steps} timesteps, got {t}")

        # 1. Explicit spatial gradients & advection features on latest observed state
        phys_grads = (compute_spatial_gradients(x[:, -1], edge_index, grad_weights)
                      if self.use_gradients else x.new_zeros((b, n, self.gradient_width)))

        # 2. Direct autoregressive linear skip
        if self.use_skip:
            flat_local = torch.cat([x.permute(0, 2, 1, 3).reshape(b, n, t * f), phys_grads], dim=-1)
            skip_delta = self.linear_skip(flat_local)
            skip_dir = self.dir_skip(flat_local)
        else:
            skip_delta = skip_dir = 0.0

        # 3. Temporal Transformer per node (unblurred local history)
        h_in = self.input_proj(x).permute(0, 2, 1, 3).reshape(b * n, t, self.hidden)
        h_temp = self.temporal_transformer(h_in + self.time_embedding[:, :t])
        h_temp = self.temporal_norm(h_temp)
        latest = h_temp[:, -1].reshape(b, n, self.hidden)
        pooled = h_temp.mean(dim=1).reshape(b, n, self.hidden)

        # 4. Fuse temporal + physical gradients, then refine via anisotropic edge message passing
        z = self.spatial_fuse(torch.cat([latest, pooled, phys_grads], dim=-1))
        if self.use_graph:
            z = self.edge_block1(z, edge_index, edge_attr)
            z = self.edge_block2(z, edge_index, edge_attr)

        nonlinear_delta = torch.cat([head(z) for head in self.linear_head], dim=-1)
        linear = persistence_base + skip_delta + nonlinear_delta

        # Persistence wind vector (sin, cos) is at channels 6, 7 of x[:, -1]
        base_dir = x[:, -1, :, 6:8]
        raw_dir = base_dir + skip_dir + self.direction_head(z)
        direction = F.normalize(raw_dir, dim=-1, eps=1e-6)
        return linear, direction
