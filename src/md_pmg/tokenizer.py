"""Single causal encoder/decoder; finite scalar quantization without EMA."""

import math
import copy
import torch
from torch import nn

from .attention import SinusoidalPosition, TransformerBlock, attention_mask, patch, patch_valid
from .features import BODY_DIM, Statistics
from .joint_motion import DECODED_DIM


def round_st(value):
    return value + (value.round() - value).detach()


class FSQ(nn.Module):
    """vector-quantize-pytorch 1.25 bound, without codebook/index allocation.

    64 levels produce [-32,...,31]/32. Quantization arithmetic stays FP32.
    """
    def __init__(self, levels=64):
        super().__init__()
        self.half_width = levels // 2
        self.half_range = (levels - 1) * 1.001 / 2
        self.offset = .5 if levels % 2 == 0 else 0.
        self.shift = math.atanh(self.offset / self.half_range)

    def forward(self, value):
        bounded = (value.float() + self.shift).tanh() * self.half_range - self.offset
        return round_st(bounded) / self.half_width

    def requantize(self, value):
        # Official detokenize path: rounding, NOT another tanh bounding pass.
        return round_st(value.float().clamp(-1, 1) * self.half_width) / self.half_width


class Tokenizer(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        spec, size, dim = config.tokenizer, config.patch, config.latent_dim
        self.encoder_input = nn.Linear(size * config.encoder_dim, spec.width)
        encoder_layer = TransformerBlock(spec)
        self.encoder_layers = nn.ModuleList(copy.deepcopy(encoder_layer) for _ in range(spec.layers))
        self.encoder_output = nn.Linear(spec.width, dim)
        self.decoder_input = nn.Linear(dim, spec.width)
        self.decoder_condition = nn.Sequential(nn.Linear(spec.width + size * 4, spec.width), nn.ReLU())
        decoder_layer = TransformerBlock(spec)
        self.decoder_layers = nn.ModuleList(copy.deepcopy(decoder_layer) for _ in range(spec.layers))
        self.decoder_output = nn.Linear(spec.width, size * config.decoded_dim)
        self.position = SinusoidalPosition(spec.width)
        self.quantizer = FSQ(config.levels)
        self.latent_stats = Statistics(dim)
        self.register_buffer("latent_stats_ready", torch.tensor(False))

    def _encode(self, body, valid):
        h = self.encoder_input(patch(body, self.config.patch))
        h = h + self.position(torch.arange(h.shape[1], device=h.device)).to(h.dtype)
        mask = attention_mask(patch_valid(valid, self.config.patch), causal=True)
        for block in self.encoder_layers:
            h = block(h, mask)
        pre = self.encoder_output(h)
        return pre, self.quantizer(pre)

    def encode(self, body, valid, standardized=False):
        _, z = self._encode(body, valid)
        return self.latent_stats.normalize(z) if standardized else z

    def requantize(self, z, standardized=False):
        """Match the quantization actually consumed by the decoder.

        Standardized input returns standardized output, so callers can retain
        a history in the same convention as generator predictions.
        """
        if standardized:
            z = self.latent_stats.denormalize(z)
        z = self.quantizer.requantize(z)
        return self.latent_stats.normalize(z) if standardized else z

    def decode(self, z, condition, valid, standardized=False):
        if standardized:
            z = self.latent_stats.denormalize(z)
        z = self.requantize(z)
        h = self.decoder_input(z)
        h = self.decoder_condition(torch.cat((h, patch(condition, self.config.patch)), -1))
        h = h + self.position(torch.arange(h.shape[1], device=h.device)).to(h.dtype)
        mask = attention_mask(patch_valid(valid, self.config.patch), causal=True)
        for block in self.decoder_layers:
            h = block(h, mask)
        return self.decoder_output(h).reshape(z.shape[0], -1, self.config.decoded_dim)

    def forward(self, body, condition, valid):
        pre, z = self._encode(body, valid)
        return self.decode(z, condition, valid), pre, z

    def freeze(self):
        self.eval().requires_grad_(False)
        return self
