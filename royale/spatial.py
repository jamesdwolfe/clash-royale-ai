"""Residual tile scores from observed positions, not reconstructed hidden board state."""
from __future__ import annotations

import torch
from torch import nn


class SpatialPlacement(nn.Module):
    """Rasterize visible tokens, then match local spatial features to each card/state."""
    def __init__(self, token_features, query_features, channels=16):
        super().__init__()
        self.tokens = nn.Sequential(nn.Linear(token_features, channels), nn.SiLU())
        self.spatial = nn.Sequential(
            nn.Conv2d(channels + 2, channels, 3, padding=1), nn.SiLU(),
            nn.Conv2d(channels, channels, 3, padding=2, dilation=2), nn.SiLU())
        self.query = nn.Sequential(nn.Linear(query_features, channels), nn.SiLU())
        # A new adapter initially leaves an existing policy exactly unchanged.
        self.gain = nn.Parameter(torch.zeros(()))

    def rasterize(self, tokens, positions, weights):
        b, n, _ = tokens.shape
        embedded = self.tokens(tokens) * weights[..., None]
        xy = positions.clamp(0, 1) * positions.new_tensor([17, 31])
        low = xy.floor().long()
        high = torch.minimum(low + 1, low.new_tensor([17, 31]))
        fraction = xy - low
        grid = embedded.new_zeros(b, embedded.shape[-1], 576)
        # Bilinear splatting retains subtile movement and masks absent tokens.
        for x, wx in ((low[..., 0], 1 - fraction[..., 0]), (high[..., 0], fraction[..., 0])):
            for y, wy in ((low[..., 1], 1 - fraction[..., 1]), (high[..., 1], fraction[..., 1])):
                index = (y * 18 + x)[:, None].expand(-1, embedded.shape[-1], -1)
                grid.scatter_add_(2, index, (embedded * (wx * wy)[..., None]).transpose(1, 2))
        return grid.reshape(b, embedded.shape[-1], 32, 18)

    def forward(self, tokens, positions, weights, queries):
        grid = self.rasterize(tokens, positions, weights)
        y, x = torch.meshgrid(torch.linspace(0, 1, 32, device=grid.device, dtype=grid.dtype),
                              torch.linspace(0, 1, 18, device=grid.device, dtype=grid.dtype),
                              indexing="ij")
        coordinates = torch.stack((x, y))[None].expand(len(grid), -1, -1, -1)
        local = self.spatial(torch.cat((grid, coordinates), 1)).flatten(2)
        return self.gain * torch.bmm(self.query(queries), local) / local.shape[1] ** .5
