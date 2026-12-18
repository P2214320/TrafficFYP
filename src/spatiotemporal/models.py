"""Sparse PDFormer-inspired and graph-temporal models for long horizons.

This is an original lightweight adaptation, NOT the official PDFormer or
Graph WaveNet implementation.  Geography uses road metadata, semantics uses
train-only correlation, and learned lag features replace PDFormer's DTW/KShape
pattern bank. Per-station tokens remain explicit throughout.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, asdict

import torch
from torch import nn, Tensor
from torch.nn import functional as F


@dataclass
class ModelConfig:
    architecture: str = "pdformer_lite"
    history: int = 288
    horizon: int = 144
    patch: int = 12
    hidden: int = 32
    heads: int = 4
    layers: int = 2
    dropout: float = .1
    node_chunk: int = 128
    residual: bool = True

    def validate(self):
        if self.architecture not in ("pdformer_lite", "sparse_gnn", "patch_time_only", "legacy_transformer"):
            raise ValueError("unknown architecture")
        if min(self.history, self.horizon, self.patch, self.hidden,
               self.heads, self.layers, self.node_chunk) <= 0:
            raise ValueError("dimensions must be positive")
        if self.history % self.patch or self.hidden % self.heads:
            raise ValueError("history must divide into patches; hidden must divide into heads")
        if self.horizon > 288:
            raise ValueError("seasonal baseline supports at most 288 steps")


def _check_graph(graph: Tensor, n: int):
    if graph.ndim != 2 or graph.shape[0] != n or graph.shape[1] == 0:
        raise ValueError("graph must contain [N,K] neighbors")
    if (graph < -1).any() or (graph >= n).any() or not (graph[:, 0] == torch.arange(n)).all():
        raise ValueError("graph requires self in column zero and -1 for absent edges")


class SparseAttention(nn.Module):
    """Dynamic, local attention, O(B * patches * N * K * D), no dense N^2 map."""
    def __init__(self, hidden, neighbors, chunk, dropout):
        super().__init__()
        self.register_buffer("neighbors", torch.as_tensor(neighbors, dtype=torch.long))
        self.query = nn.Linear(hidden, hidden, bias=False)
        self.key = nn.Linear(hidden, hidden, bias=False)
        self.value = nn.Linear(hidden, hidden, bias=False)
        self.output = nn.Linear(hidden, hidden)
        self.chunk = chunk
        self.scale = hidden ** -.5
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: Tensor, pattern: Tensor | None = None):
        source = x if pattern is None else x + pattern
        q, k, v = self.query(x), self.key(source), self.value(source)
        pieces = []
        for start in range(0, x.size(2), self.chunk):
            ix = self.neighbors[start:start + self.chunk]
            safe = ix.clamp_min(0)
            key = k[:, :, safe, :]
            value = v[:, :, safe, :]
            score = (q[:, :, start:start + len(ix), None, :] * key).sum(-1) * self.scale
            score = score.masked_fill(ix[None, None] < 0, -torch.inf)
            weights = self.dropout(score.softmax(dim=-1))
            pieces.append((weights.unsqueeze(-1) * value).sum(-2))
        return self.output(torch.cat(pieces, dim=2))


class SparseGraphMean(nn.Module):
    def __init__(self, hidden, neighbors, chunk):
        super().__init__()
        self.register_buffer("neighbors", torch.as_tensor(neighbors, dtype=torch.long))
        self.node_projection = nn.Linear(hidden, hidden)
        self.neighbor_projection = nn.Linear(hidden, hidden)
        self.chunk = chunk

    def forward(self, x):
        out = []
        for start in range(0, x.size(2), self.chunk):
            ix = self.neighbors[start:start + self.chunk]
            valid = ix.ge(0)
            values = x[:, :, ix.clamp_min(0), :]
            mean = (values * valid[None, None, :, :, None]).sum(-2)
            mean = mean / valid.sum(-1)[None, None, :, None].clamp_min(1)
            out.append(mean)
        return self.node_projection(x) + self.neighbor_projection(torch.cat(out, dim=2))


class SpatialTemporalBlock(nn.Module):
    def __init__(self, config, geo, sem, depth):
        super().__init__()
        d = config.hidden
        self.mode = config.architecture
        self.spatial_norm = nn.LayerNorm(d)
        self.temporal_norm = nn.LayerNorm(d)
        self.ffn_norm = nn.LayerNorm(d)
        self.dropout = nn.Dropout(config.dropout)
        self.ffn = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Dropout(config.dropout),
                                 nn.Linear(2 * d, d))
        if self.mode == "pdformer_lite":
            self.geo = SparseAttention(d, geo, config.node_chunk, config.dropout)
            self.sem = SparseAttention(d, sem, config.node_chunk, config.dropout)
            self.mix = nn.Linear(2 * d, d)
        elif self.mode == "sparse_gnn":
            self.geo = SparseGraphMean(d, geo, config.node_chunk)
            self.sem = SparseGraphMean(d, sem, config.node_chunk)
            self.mix = nn.Linear(2 * d, d)
        if self.mode == "sparse_gnn":
            self.dilation = 2 ** depth
            self.temporal = nn.Conv1d(d, d, 3, dilation=self.dilation)
        else:
            self.temporal = nn.MultiheadAttention(d, config.heads, config.dropout, batch_first=True)

    def forward(self, x, pattern):
        if self.mode == "pdformer_lite":
            z = self.spatial_norm(x)
            x = x + self.dropout(self.mix(torch.cat((self.geo(z, pattern), self.sem(z)), -1)))
        elif self.mode == "sparse_gnn":
            z = self.spatial_norm(x)
            x = x + self.dropout(self.mix(torch.cat((self.geo(z), self.sem(z)), -1)))
        b, p, n, d = x.shape
        z = self.temporal_norm(x).permute(0, 2, 1, 3).reshape(b * n, p, d)
        if self.mode == "sparse_gnn":
            z = self.temporal(F.pad(z.transpose(1, 2), (2 * self.dilation, 0))).transpose(1, 2)
        else:
            z, _ = self.temporal(z, z, z, need_weights=False)
        z = z.reshape(b, n, p, d).permute(0, 2, 1, 3)
        x = x + self.dropout(z)
        return x + self.dropout(self.ffn(self.ffn_norm(x)))


class TrafficST(nn.Module):
    """[B,T,N,2] -> [B,H,N]; direct multi-step forecast, no future observations."""
    def __init__(self, config: ModelConfig, geo, sem):
        super().__init__()
        config.validate()
        self.config = config
        geo, sem = torch.as_tensor(geo, dtype=torch.long), torch.as_tensor(sem, dtype=torch.long)
        self.n = geo.shape[0]
        _check_graph(geo, self.n)
        _check_graph(sem, self.n)
        self.patch_count = config.history // config.patch
        d = config.hidden
        self.patch_embedding = nn.Linear(2 * config.patch, d)
        self.node_embedding = nn.Parameter(torch.empty(self.n, d))
        self.position = nn.Parameter(torch.empty(self.patch_count, d))
        nn.init.normal_(self.node_embedding, std=.02)
        nn.init.normal_(self.position, std=.02)
        # 5-minute slots (time of day + day of week), not just hourly codes.
        self.slot = nn.Embedding(288, d)
        self.weekday = nn.Embedding(7, d)
        self.delay_pattern = nn.Linear(4, d, bias=False)
        self.blocks = nn.ModuleList(SpatialTemporalBlock(config, geo, sem, i)
                                    for i in range(config.layers))
        self.head = nn.Sequential(nn.LayerNorm(2 * d), nn.Linear(2 * d, d), nn.GELU(),
                                  nn.Linear(d, config.horizon))
        if config.residual:
            nn.init.zeros_(self.head[-1].weight)
            nn.init.zeros_(self.head[-1].bias)

    def forward(self, x, past_codes, seasonal):
        b, t, n, c = x.shape
        cfg = self.config
        if (t, n, c) != (cfg.history, self.n, 2):
            raise ValueError("wrong input shape")
        if tuple(seasonal.shape) != (b, cfg.horizon, n):
            raise ValueError("wrong baseline shape")
        p = self.patch_count
        patches = x.reshape(b, p, cfg.patch, n, c).permute(0, 1, 3, 2, 4)
        tokens = self.patch_embedding(patches.reshape(b, p, n, 2 * cfg.patch))
        ends = torch.arange(cfg.patch - 1, t, cfg.patch, device=x.device)
        codes = past_codes[:, ends]
        calendar = self.slot(codes % 288) + self.weekday(codes // 288)
        z = (tokens + self.node_embedding[None, None, :, :] +
             self.position[None, :, None, :] + calendar[:, :, None, :])
        # Learn from each neighbor's last four 5-minute observations.
        # Only values at or before a patch endpoint are used.
        lag_indices = (ends[:, None] - torch.arange(4, device=x.device)[None, :]).clamp_min(0)
        lag_values = x[:, lag_indices, :, 0].permute(0, 1, 3, 2)
        pattern = self.delay_pattern(lag_values)
        for block in self.blocks:
            z = block(z, pattern)
        summary = torch.cat((z[:, -1], z.mean(dim=1)), dim=-1)
        forecast = self.head(summary).transpose(1, 2)
        return forecast + seasonal if cfg.residual else forecast


class LegacyControl(nn.Module):
    """Existing TrafficTransformer retrained on the new observed-only protocol."""
    def __init__(self, config, geo, sem):
        super().__init__()
        from src.model import TrafficTransformer
        config.validate()
        if config.history < config.horizon:
            raise ValueError("legacy Transformer requires history >= horizon")
        self.config = config
        self.legacy = TrafficTransformer(num_stations=len(geo), input_steps=config.history,
                                         forecast_steps=config.horizon, d_model=128,
                                         nhead=8, num_encoder_layers=3,
                                         dim_feedforward=512, dropout=.1, spatial_mode="none")

    def forward(self, x, past_codes, seasonal):
        flow = x[..., 0]
        steps = torch.arange(1, self.config.horizon + 1, device=x.device)
        future_codes = (past_codes[:, -1, None] + steps[None, :]) % (7 * 288)
        prediction = self.legacy(flow, past_codes // 12, future_codes // 12)
        residual = prediction - flow[:, :self.config.horizon, :]
        return residual + seasonal if self.config.residual else residual


def build_model(config: ModelConfig, geo, sem):
    return (LegacyControl(config, geo, sem) if config.architecture == "legacy_transformer"
            else TrafficST(config, geo, sem))
