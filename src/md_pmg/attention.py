"""Post-norm Transformer blocks; SDPA avoids materializing attention weights."""

import math
import torch
from torch import nn
from torch.nn import functional as F


class SinusoidalPosition(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.register_buffer("frequency", 10000. ** (-torch.arange(0, width, 2).float() / width),
                             persistent=False)

    def forward(self, index):
        phase = index[..., None].float() * self.frequency
        return torch.stack((phase.sin(), phase.cos()), -1).flatten(-2)


class Attention(nn.Module):
    def __init__(self, width, heads, cross=False):
        super().__init__()
        if width % heads:
            raise ValueError("Attention width must be divisible by head count")
        self.heads, self.head_dim, self.cross = heads, width // heads, cross
        if cross:
            self.query = nn.Linear(width, width)
            self.key_value = nn.Linear(width, 2 * width)
        else:
            self.qkv = nn.Linear(width, 3 * width)
        self.output = nn.Linear(width, width)
        # Match nn.MultiheadAttention initialization, not nn.Linear defaults.
        if cross:
            bound = math.sqrt(6 / (4 * width))
            nn.init.uniform_(self.query.weight, -bound, bound)
            nn.init.uniform_(self.key_value.weight, -bound, bound)
            nn.init.zeros_(self.query.bias)
            nn.init.zeros_(self.key_value.bias)
        else:
            nn.init.xavier_uniform_(self.qkv.weight)
            nn.init.zeros_(self.qkv.bias)
        nn.init.zeros_(self.output.bias)

    def forward(self, x, allowed=None, memory=None):
        if self.cross:
            q = self.query(x)
            k, v = self.key_value(memory).chunk(2, -1)
        else:
            q, k, v = self.qkv(x).chunk(3, -1)
        q, k, v = (t.unflatten(-1, (self.heads, self.head_dim)).transpose(1, 2)
                   for t in (q, k, v))
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=allowed, dropout_p=0.)
        return self.output(y.transpose(1, 2).flatten(-2))


class TransformerBlock(nn.Module):
    def __init__(self, spec, terrain=False):
        super().__init__()
        self.self_attention = Attention(spec.width, spec.heads)
        self.norm_self = nn.LayerNorm(spec.width)
        self.feedforward = nn.Sequential(nn.Linear(spec.width, spec.ffn), nn.GELU(),
                                        nn.Linear(spec.ffn, spec.width))
        self.norm_ffn = nn.LayerNorm(spec.width)
        self.cross_attention = Attention(spec.width, spec.heads, cross=True) if terrain else None
        if terrain:
            self.norm_cross = nn.LayerNorm(spec.width)

    def forward(self, x, allowed=None, terrain=None):
        x = self.norm_self(x + self.self_attention(x, allowed))
        if self.cross_attention is not None:
            x = self.norm_cross(x + self.cross_attention(x, memory=terrain))
        return self.norm_ffn(x + self.feedforward(x))


def attention_mask(valid, causal=False):
    allowed = valid[:, None, None, :]
    if causal:
        index = torch.arange(valid.shape[1], device=valid.device)
        allowed = allowed & (index[:, None] >= index[None, :])[None, None]
    return allowed


def patch(x, size=4):
    if x.shape[1] % size:
        raise ValueError(f"Frame count {x.shape[1]} is not divisible by {size}")
    return x.reshape(x.shape[0], x.shape[1] // size, size*x.shape[-1])


def patch_valid(valid, size=4):
    return valid.reshape(valid.shape[0], -1, size).all(-1)
