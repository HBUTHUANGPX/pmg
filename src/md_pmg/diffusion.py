"""Body-only x0 prediction and deterministic DDIM."""

import math
import torch
from torch import nn


class Diffusion(nn.Module):
    def __init__(self, steps=10):
        super().__init__()
        a = lambda t: math.cos((t + .008) / 1.008 * math.pi / 2) ** 2
        beta = torch.tensor([min(1-a((i+1)/steps)/a(i/steps), .999) for i in range(steps)])
        self.register_buffer("alpha", (1-beta).cumprod(0))
        self.steps = steps

    def noise(self, clean, time, noise=None):
        a = self.alpha.index_select(0, time)[:, None, None]
        noise = torch.randn_like(clean) if noise is None else noise
        return a.sqrt() * clean + (1-a).sqrt() * noise

    def schedule(self, steps):
        if not 1 <= steps <= self.steps:
            raise ValueError(f"DDIM steps must be in [1,{self.steps}]")
        if steps == 1:
            return [self.steps - 1]
        return [round(i * (self.steps-1)/(steps-1)) for i in range(steps-1, -1, -1)]

    def ddim(self, noisy, clean, time, previous):
        a = self.alpha[time]
        prior = self.alpha[previous] if previous >= 0 else self.alpha.new_ones(())
        epsilon = (noisy - a.sqrt() * clean) / (1-a).sqrt()
        return prior.sqrt() * clean + (1-prior).sqrt() * epsilon
