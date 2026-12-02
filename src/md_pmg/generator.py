"""One direct Root forward, then Body diffusion; complete historical decoding."""

from dataclasses import dataclass
import copy
import torch
from torch import nn

from .attention import SinusoidalPosition, TransformerBlock, attention_mask, patch, patch_valid
from .diffusion import Diffusion
from .erp import TerrainEncoder
from .features import root_conditions


@dataclass
class Request:
    # All features standardized; masks True = known/valid. H,G,F divisible by 4.
    history_root: torch.Tensor
    history_latent: torch.Tensor
    history_valid: torch.Tensor
    conditions: torch.Tensor       # [B,G+F,explicit_dim], unknown standardized values = 0
    known: torch.Tensor            # same shape; explicit_dim is 390 legacy / 74 local-v2
    generation_valid: torch.Tensor # [B,G]
    erp: torch.Tensor              # [B,2,40,40], already prepared
    text: torch.Tensor             # [B,L,4096]; official pooled interface uses first token
    text_valid: torch.Tensor       # reserved adapter field; official use_text_mask=False
    first_heading: torch.Tensor    # [B,2], physical cos/sin of first history


class Branch(nn.Module):
    def __init__(self, config, body=False):
        super().__init__()
        spec = config.body if body else config.root
        p, d = config.patch, config.latent_dim
        self.is_body, self.patch = body, p
        self.explicit_dim = config.explicit_dim
        self.history = nn.Linear(p * (4 if body else 5) + d, spec.width)
        current_dim = (p*4+d+p*(self.explicit_dim-5)+p*self.explicit_dim
                       if body else p*2*self.explicit_dim)
        self.current = nn.Linear(current_dim, spec.width)
        self.future = nn.Linear(p*2*self.explicit_dim, spec.width)
        self.text = nn.Linear(config.text_dim, spec.width)
        self.heading = nn.Linear(2, spec.width)
        # G1-Horizon52 exposes one pooled text token; official learned prefix
        # embedding uses the nn.Embedding unit-normal initialization.
        self.prefix_position = nn.Parameter(torch.randn(1, 3 if body else 2, spec.width))
        self.position = SinusoidalPosition(spec.width)
        self.terrain = TerrainEncoder(spec.width)
        block = TransformerBlock(spec, terrain=True)
        self.blocks = nn.ModuleList(copy.deepcopy(block) for _ in range(spec.layers))
        self.output = nn.Linear(spec.width, d if body else p * 5)
        if body:
            self.timestep = nn.Sequential(nn.Linear(spec.width, spec.width), nn.SiLU(),
                                          nn.Linear(spec.width, spec.width))

    def forward(self, request, terrain, root_condition=None, noisy=None, time=None):
        p = self.patch
        h = request.history_root.shape[1] // p
        g = request.generation_valid.shape[1] // p
        known = request.known
        values = torch.where(known, request.conditions, torch.zeros_like(request.conditions))
        # Official explicit-condition order: packed Root, packed Body, packed mask.
        v = torch.cat((patch(values[..., :5], p), patch(values[..., 5:], p)), -1)
        m = patch(known.to(values.dtype), p)
        if self.is_body:
            history = torch.cat((patch(root_condition[:, :h*p], p), request.history_latent), -1)
            current = torch.cat((patch(root_condition[:, h*p:(h+g)*p], p), noisy,
                                 patch(values[:, :g*p, 5:], p), m[:, :g]), -1)
        else:
            history = torch.cat((patch(request.history_root, p), request.history_latent), -1)
            current = torch.cat((v[:, :g], m[:, :g]), -1)
        future = torch.cat((v[:, g:], m[:, g:]), -1)
        x = torch.cat((self.history(history), self.current(current), self.future(future)), 1)
        positions = torch.arange(x.shape[1], device=x.device) - h
        x = x + self.position(positions).to(x.dtype)
        text = request.text[:, :1]
        if text.shape[1] == 0:
            text = values.new_zeros(values.shape[0], 1, self.text.in_features)
        one_valid = torch.ones_like(request.history_valid[:, :1])
        prefix = [self.text(text)]
        masks = [one_valid]
        if self.is_body:
            prefix.append(self.timestep(self.position(time))[:, None])
            masks.append(one_valid)
        prefix.append(self.heading(request.first_heading)[:, None])
        masks.append(one_valid)
        prefix = torch.cat(prefix, 1)
        prefix = prefix + self.prefix_position[:, :prefix.shape[1]]
        future_valid = known[:, g*p:].reshape(known.shape[0], -1, p*self.explicit_dim).any(-1)
        valid = torch.cat((*masks, patch_valid(request.history_valid, p),
                           patch_valid(request.generation_valid, p), future_valid), 1)
        x = torch.cat((prefix, x), 1)
        mask = attention_mask(valid)
        for block in self.blocks:
            x = block(x, mask, terrain)
        x = self.output(x[:, prefix.shape[1]+h:prefix.shape[1]+h+g])
        return x if self.is_body else x.reshape(x.shape[0], -1, 5)


class Generator(nn.Module):
    def __init__(self, config, tokenizer, stats):
        super().__init__()
        self.config, self.tokenizer, self.stats = config, tokenizer.freeze(), stats
        self.root = Branch(config)
        self.body = Branch(config, body=True)
        self.diffusion = Diffusion(config.diffusion_steps)

    def train(self, mode=True):
        super().train(mode)
        self.tokenizer.eval()
        return self

    def conditions_from_root(self, request, predicted):
        root = self.stats.root.denormalize(torch.cat((request.history_root, predicted), 1))
        lengths = request.history_valid.sum(1) + request.generation_valid.sum(1)
        return self.stats.condition.normalize(root_conditions(
            root, self.config.fps, lengths, local=self.config.local))

    def decode(self, request, predicted_root, latent, condition=None):
        if condition is None:
            condition = self.conditions_from_root(request, predicted_root)
        all_latent = torch.cat((request.history_latent, latent), 1)
        valid = torch.cat((request.history_valid, request.generation_valid), 1)
        decoded = self.tokenizer.decode(all_latent, condition, valid, standardized=True)
        return decoded[:, request.history_root.shape[1]:]

    def forward(self, request, target_latent, time=None, noise=None):
        root_memory, body_memory = self.root.terrain(request.erp), self.body.terrain(request.erp)
        root = self.root(request, root_memory)
        condition = self.conditions_from_root(request, root)
        if time is None:
            time = torch.randint(self.config.diffusion_steps, (root.shape[0],), device=root.device)
        noisy = self.diffusion.noise(target_latent, time, noise)
        latent = self.body(request, body_memory, condition.detach(), noisy, time)
        return root, latent, self.decode(request, root, latent, condition=condition)

    @torch.no_grad()
    def generate(self, request, steps=10, noise=None, guidance=None):
        """guidance=(text_weight, spatial_weight), or None for one branch."""
        base = request
        if guidance is not None:
            values = []
            for name in request.__dataclass_fields__:
                v = getattr(request, name)
                if name == "text":
                    values.append((name, torch.cat((torch.zeros_like(v), v, torch.zeros_like(v)))))
                elif name in ("conditions", "known"):
                    values.append((name, torch.cat((torch.zeros_like(v), torch.zeros_like(v), v))))
                else:
                    values.append((name, torch.cat((v, v, v))))
            request = Request(**dict(values))
        root_memory, body_memory = self.root.terrain(request.erp), self.body.terrain(request.erp)
        roots = self.root(request, root_memory)
        condition = self.conditions_from_root(request, roots)
        n, frames = base.generation_valid.shape
        shape = (n, frames // self.config.patch, self.config.latent_dim)
        z = torch.randn(shape, device=roots.device) if noise is None else noise.clone()
        schedule = self.diffusion.schedule(steps)
        for i, time in enumerate(schedule):
            z_input = torch.cat((z, z, z)) if guidance is not None else z
            times = torch.full((z_input.shape[0],), time, device=z.device, dtype=torch.long)
            clean = self.body(request, body_memory, condition, z_input, times)
            if guidance is not None:
                u, text, spatial = clean.chunk(3)
                clean = u + guidance[0]*(text-u) + guidance[1]*(spatial-u)
            z = self.diffusion.ddim(z, clean, time, schedule[i+1] if i+1 < len(schedule) else -1)
        if guidance is not None:
            u, text, spatial = roots.chunk(3)
            roots = u + guidance[0]*(text-u) + guidance[1]*(spatial-u)
            decoded = self.decode(base, roots, z)
        else:
            decoded = self.decode(base, roots, z, condition=condition)
        return roots, z, decoded
