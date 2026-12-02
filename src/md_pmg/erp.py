"""Metric optical depth + validity, no camera pose or observation-age input."""

import torch
from torch import nn
from .attention import SinusoidalPosition


def prepare_erp(depth, valid, augment=False):
    valid = valid & torch.isfinite(depth) & (depth > 0)
    depth = torch.where(valid, depth, torch.zeros_like(depth))
    if augment:
        depth = depth + (torch.rand_like(depth) * 2 - 1) * .05
        b, h, w = depth.shape
        mode = torch.rand(b, device=depth.device)
        size = torch.randint(10, 33, (b, 2), device=depth.device)
        origin = (torch.rand(b, 2, device=depth.device) *
                  (depth.new_tensor((h, w)) - size + 1)).long()
        rows = torch.arange(h, device=depth.device)[None, :, None]
        cols = torch.arange(w, device=depth.device)[None, None, :]
        rectangle = ((rows >= origin[:, 0, None, None]) &
                     (rows < (origin[:, 0] + size[:, 0])[:, None, None]) &
                     (cols >= origin[:, 1, None, None]) &
                     (cols < (origin[:, 1] + size[:, 1])[:, None, None]))
        valid = valid & (mode[:, None, None] >= .1)
        valid = valid & ~((mode[:, None, None] < .3) & rectangle)
    depth = torch.where(valid, depth.clamp(0, 8) / 8, torch.zeros_like(depth))
    return torch.stack((depth, valid.to(depth.dtype)), 1)


class TerrainEncoder(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.cnn = nn.Sequential(nn.Conv2d(2, 32, 3, 2, 1), nn.GELU(),
                                 nn.Conv2d(32, 64, 3, 2, 1), nn.GELU(),
                                 nn.Conv2d(64, 128, 3, 2, 1), nn.GELU())
        self.projection = nn.Linear(128, width)
        self.missing = nn.Parameter(torch.zeros(1, 1, width))
        pe = SinusoidalPosition(width // 2)
        row, col = torch.meshgrid(torch.arange(5), torch.arange(5), indexing="ij")
        self.register_buffer("position", torch.cat((pe(row.flatten()), pe(col.flatten())), -1),
                             persistent=False)

    def forward(self, erp):
        valid = erp[:, 1:2] > .5
        image = torch.cat((torch.where(valid, erp[:, :1], torch.zeros_like(erp[:, :1])),
                           valid.to(erp.dtype)), 1)
        feature = self.projection(self.cnn(image).flatten(2).transpose(1, 2))
        feature = torch.where(valid.flatten(1).any(-1)[:, None, None], feature, self.missing)
        return feature + self.position
