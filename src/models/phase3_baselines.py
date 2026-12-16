"""One-day baselines adapted to the same persistence and circular outputs as PIGT."""
import torch
from torch import nn
from torch.nn import functional as F


class ResidualForecast(nn.Module):
    def forward(self, x, edge_index, edge_attr, grad_weights, persistence_base):
        delta = self.predict_delta(x, edge_index)
        return (persistence_base + delta[..., :7],
                F.normalize(x[:, -1, :, 6:8] + delta[..., 7:], dim=-1, eps=1e-6))


class GRU(ResidualForecast):
    def __init__(self):
        super().__init__()
        self.cell = nn.GRUCell(14, 32)
        self.head = nn.Linear(32, 9)

    def predict_delta(self, x, edge_index):
        b, t, n, f = x.shape
        h = x.new_zeros((b*n, 32))
        for step in x.unbind(1):
            h = self.cell(step.reshape(b*n, f), h)
        return self.head(h).reshape(b, n, 9)


class DLinear(ResidualForecast):
    """Independent temporal projections for each dynamic channel."""
    def __init__(self):
        super().__init__()
        self.weights = nn.Parameter(torch.zeros(2, 9, 7))
        self.bias = nn.Parameter(torch.zeros(9))

    def predict_delta(self, x, edge_index):
        # Pressure precedes the direction vector in the output contract.
        z = torch.cat((x[..., :6], x[..., 8:9], x[..., 6:8]), -1).permute(0, 2, 3, 1)
        padded = torch.cat((z[..., :1], z, z[..., -1:]), -1)
        trend = (padded[..., :-2] + padded[..., 1:-1] + padded[..., 2:]) / 3
        return ((trend * self.weights[0] + (z-trend) * self.weights[1]).sum(-1)
                + self.bias)


class STGCN(ResidualForecast):
    """Gated temporal convolutions around a first-order spatial graph filter."""
    def __init__(self):
        super().__init__()
        self.before = nn.Conv2d(14, 64, (3, 1))
        self.graph = nn.Linear(64, 32)
        self.after = nn.Conv2d(32, 64, (3, 1))
        self.head = nn.Conv2d(32, 9, (3, 1))

    def predict_delta(self, x, edge_index):
        h = F.glu(self.before(x.permute(0, 3, 1, 2)), dim=1).permute(0, 2, 3, 1)
        src, dst = edge_index
        neighbors = torch.zeros_like(h).index_add_(2, dst, h.index_select(2, src))
        degree = h.new_zeros(h.size(2)).index_add_(0, dst, h.new_ones(dst.numel()))
        neighbors = neighbors / degree.clamp_min(1).view(1, 1, -1, 1)
        z = F.relu(self.graph(torch.cat((h, neighbors), -1)) + h)
        z = F.glu(self.after(z.permute(0, 3, 1, 2)), dim=1)
        return self.head(z).squeeze(2).transpose(1, 2)


MODELS = {"gru": GRU, "dlinear": DLinear, "stgcn": STGCN}
