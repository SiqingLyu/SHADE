"""Residual multilayer perceptron used by the Stage-2 estimator."""

import torch
import torch.nn as nn


class ResBlock(nn.Module):
    def __init__(self, hidden_dim, dropout_rate):
        super().__init__()
        self.layer = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout_rate),
            nn.Linear(hidden_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout_rate),
        )

    def forward(self, x):
        return x + self.layer(x)


class OptimizedResModel_BigData(nn.Module):
    """Estimate nonnegative Rs and bounded diffuse fraction Kd."""

    def __init__(
        self,
        input_dim=22,
        hidden_dim=1024,
        num_blocks=10,
        spatial_dims=(3, 32, 64),
        temporal_dims=(8, 32, 64),
        dropout_rate=0.1,
    ):
        super().__init__()
        self.spatial_branch = nn.Sequential(
            nn.Linear(spatial_dims[0], spatial_dims[1]),
            nn.BatchNorm1d(spatial_dims[1]),
            nn.GELU(),
            nn.Linear(spatial_dims[1], spatial_dims[2]),
        )
        self.temporal_branch = nn.Sequential(
            nn.Linear(temporal_dims[0], temporal_dims[1]),
            nn.BatchNorm1d(temporal_dims[1]),
            nn.GELU(),
            nn.Linear(temporal_dims[1], temporal_dims[2]),
        )
        fused_dim = input_dim + spatial_dims[2] + temporal_dims[2]
        self.input_proj = nn.Sequential(
            nn.Linear(fused_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.GELU(),
        )
        self.blocks = nn.ModuleList(
            [ResBlock(hidden_dim, dropout_rate) for _ in range(num_blocks)]
        )
        self.head_rs = nn.Sequential(
            nn.Linear(hidden_dim, 64),
            nn.GELU(),
            nn.Linear(64, 1),
            nn.Softplus(),
        )
        self.head_kd = nn.Sequential(
            nn.Linear(hidden_dim, 64),
            nn.GELU(),
            nn.Linear(64, 1),
            nn.Sigmoid(),
        )

    def forward(self, features):
        spatial = self.spatial_branch(features[:, -11:-8])
        temporal = self.temporal_branch(features[:, -8:])
        main = features[:, :-11]
        hidden = self.input_proj(torch.cat([main, spatial, temporal], dim=1))
        for block in self.blocks:
            hidden = block(hidden)
        return self.head_rs(hidden), self.head_kd(hidden)


__all__ = ["OptimizedResModel_BigData"]
