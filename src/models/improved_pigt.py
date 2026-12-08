"""Residual graph + short-window temporal convolution forecaster."""
import torch
from torch import nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv


class ResidualTemporalBlock(nn.Module):
    def __init__(self, width: int, dilation: int, dropout: float):
        super().__init__()
        self.conv = nn.Conv1d(width, width, kernel_size=3, padding=dilation, dilation=dilation)
        self.norm = nn.GroupNorm(1, width)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        return x + self.dropout(torch.nn.functional.gelu(self.norm(self.conv(x))))


class ImprovedPIGT(nn.Module):
    """Residual GCN per day, temporal Transformer, persistence decoder.

    Input has 14 channels: the original 12 non-direction features plus
    sin/cos of input wind direction. Output is seven standardized linear
    increments and a two-component unit-circle wind-direction prediction.
    """
    def __init__(self, in_features=14, hidden=32, dropout=0.1, temporal_type="transformer",
                 use_graph=True, use_temporal=True, nhead=4, transformer_layers=1, max_time_steps=7):
        super().__init__()
        if temporal_type not in {"transformer", "tcn"}:
            raise ValueError("temporal_type must be 'transformer' or 'tcn'")
        self.temporal_type = temporal_type
        self.use_graph = use_graph
        self.use_temporal = use_temporal
        self.input = nn.Linear(in_features, hidden)
        self.gcn1 = GCNConv(hidden, hidden)
        self.gcn2 = GCNConv(hidden, hidden)
        self.spatial_norm1 = nn.LayerNorm(hidden)
        self.spatial_norm2 = nn.LayerNorm(hidden)
        self.temporal = nn.Sequential(
            ResidualTemporalBlock(hidden, 1, dropout),
            ResidualTemporalBlock(hidden, 2, dropout),
        )
        self.time_embedding = nn.Parameter(torch.zeros(1, max_time_steps, hidden))
        encoder = nn.TransformerEncoderLayer(
            d_model=hidden, nhead=nhead, dim_feedforward=hidden * 2,
            dropout=dropout, activation="gelu", batch_first=True, norm_first=True,
        )
        self.temporal_transformer = nn.TransformerEncoder(encoder, num_layers=transformer_layers)
        self.temporal_norm = nn.LayerNorm(hidden)
        self.fuse = nn.Sequential(nn.Linear(hidden * 2, hidden), nn.GELU(), nn.Dropout(dropout), nn.LayerNorm(hidden))
        self.linear_head = nn.ModuleList([nn.Sequential(nn.Linear(hidden, hidden // 2), nn.GELU(), nn.Linear(hidden // 2, 1)) for _ in range(7)])
        self.direction_head = nn.Sequential(nn.Linear(hidden, hidden // 2), nn.GELU(), nn.Linear(hidden // 2, 2))

    def forward(self, x, edge_index, persistence_base):
        b, t, n, f = x.shape
        if not self.use_temporal:
            # Graph-only ablation: use the latest observed day and spatial
            # message passing, with no temporal aggregation.
            h = self.input(x[:, -1]).reshape(b * n, -1)
            latest_edges = edge_index
            if self.use_graph:
                offsets = torch.arange(b, device=edge_index.device, dtype=torch.long).view(-1, 1, 1) * n
                latest_edges = (edge_index.unsqueeze(0) + offsets).permute(1, 0, 2).reshape(2, -1)
                h = self.spatial_norm1(h + F.gelu(self.gcn1(h, latest_edges)))
                h = self.spatial_norm2(h + F.gelu(self.gcn2(h, latest_edges)))
            latest = h
            pooled = h
            z = self.fuse(torch.cat([latest, pooled], dim=-1)).reshape(b, n, -1)
            delta = torch.cat([head(z) for head in self.linear_head], dim=-1)
            linear = persistence_base + delta
            direction = torch.nn.functional.normalize(self.direction_head(z), dim=-1, eps=1e-6)
            return linear, direction
        h = self.input(x).reshape(b * t * n, -1)
        if self.use_graph:
            offsets = torch.arange(b * t, device=edge_index.device, dtype=torch.long).view(-1, 1, 1) * n
            edges = (edge_index.unsqueeze(0) + offsets).permute(1, 0, 2).reshape(2, -1)
            spatial = self.spatial_norm1(h + F.gelu(self.gcn1(h, edges)))
            spatial = self.spatial_norm2(spatial + F.gelu(self.gcn2(spatial, edges)))
        else:
            spatial = h
        sequence = spatial.reshape(b, t, n, -1).permute(0, 2, 1, 3).reshape(b * n, t, -1)
        if self.use_temporal:
            if t > self.time_embedding.shape[1]:
                raise ValueError(f"Model supports at most {self.time_embedding.shape[1]} steps; got {t}")
            if self.temporal_type == "transformer":
                temporal = self.temporal_transformer(sequence + self.time_embedding[:, :t])
                temporal = self.temporal_norm(temporal)
                latest = temporal[:, -1]
                pooled = temporal.mean(dim=1)
            else:
                temporal = self.temporal(sequence.transpose(1, 2))
                latest = temporal[:, :, -1]
                pooled = temporal.mean(dim=-1)
        else:
            latest = sequence[:, -1]
            pooled = latest
        z = self.fuse(torch.cat([latest, pooled], dim=-1)).reshape(b, n, -1)
        delta = torch.cat([head(z) for head in self.linear_head], dim=-1)
        linear = persistence_base + delta
        direction = self.direction_head(z)
        direction = torch.nn.functional.normalize(direction, dim=-1, eps=1e-6)
        return linear, direction
