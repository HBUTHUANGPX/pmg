"""Physical features in Z-up; Root horizontal axes are X/Y."""

import torch
from torch import nn
from torch.nn import functional as F

NODES, BODY_DIM, ROOT_DIM, COND_DIM = 32, 385, 5, 4
POSITION = slice(0, 93)
ROTATION = slice(93, 285)
VELOCITY = slice(285, 381)
CONTACT = slice(381, 385)


def horizontal_position(position):
    """Keep network X/Y on-device, without uploading a constant mask."""
    return torch.stack((position[..., 0], position[..., 1],
                        torch.zeros_like(position[..., 2])), -1)


def matrix_to_6d(matrix):
    return matrix[..., :, :2].transpose(-1, -2).flatten(-2)


def rotation_6d_to_matrix(value):
    a, b = value[..., :3], value[..., 3:]
    fallback = torch.zeros_like(a)
    fallback[..., 0] = 1
    a = F.normalize(torch.where(a.norm(dim=-1, keepdim=True) > 1e-6, a, fallback), dim=-1)
    b = b - (a * b).sum(-1, keepdim=True) * a
    fallback = F.one_hot(a.abs().argmin(-1), 3).to(a)
    fallback = fallback - (fallback * a).sum(-1, keepdim=True) * a
    b = F.normalize(torch.where(b.norm(dim=-1, keepdim=True) > 1e-6, b, fallback), dim=-1)
    return torch.stack((a, b, torch.cross(a, b, dim=-1)), -1)


def quaternion_to_matrix(q):
    w, x, y, z = F.normalize(q, dim=-1).unbind(-1)
    return torch.stack((
        1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w),
        2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w),
        2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y),
    ), -1).reshape(*q.shape[:-1], 3, 3)


def wrap(angle):
    return torch.atan2(angle.sin(), angle.cos())


def forward_difference(x, fps=25, lengths=None, angular=False):
    """B,T,...; duplicate the last *valid* difference, never a padded frame."""
    delta = x[:, 1:] - x[:, :-1]
    delta = wrap(delta) if angular else delta
    if lengths is None:
        return torch.cat((delta, delta[:, -1:]), 1) * fps
    index = torch.arange(x.shape[1], device=x.device)[None].expand(x.shape[0], -1)
    index = torch.minimum(index, (lengths - 2).clamp_min(0)[:, None])
    index = index.reshape(*index.shape, *([1] * (x.ndim - 2))).expand_as(x)
    return delta.gather(1, index) * fps


def root_conditions(root, fps=25, lengths=None, *, local=False):
    if local:
        from .local_motion import conditions
        return conditions(root, fps, lengths)
    angle = torch.atan2(root[..., 4], root[..., 3])
    rate = forward_difference(angle, fps, lengths, angular=True)
    velocity = forward_difference(root[..., :3], fps, lengths)
    return torch.stack((rate, velocity[..., 0], velocity[..., 1], root[..., 2]), -1)


def build_features(position, rotation, support_height, support_id, fps=25,
                   contact_distance=0.03, contact_speed=0.05, lengths=None, *, link_velocity=True):
    """Cached FK in, physical g/b out. Support arrays cover the four sole points.

    Call separately on visible history and future, then concatenate bodies.
    Otherwise the final historical velocity would reveal the first future frame.
    """
    if link_velocity:
        velocity = forward_difference(position, fps, lengths)
        foot_velocity = velocity[..., 28:, :]
    else:
        # Compatibility container only; v2 networks never read link velocities.
        foot_velocity = forward_difference(position[..., 28:, :], fps, lengths)
        velocity = torch.zeros_like(position)
    hips = position[..., 16, :] - position[..., 22, :]
    heading = torch.atan2(hips[..., 0], -hips[..., 1])
    root = torch.cat((position[..., 0, :], heading.cos()[..., None],
                      heading.sin()[..., None]), -1)
    horizontal = horizontal_position(root[..., :3])
    contact = ((position[..., 28:, 2] - support_height).abs() < contact_distance)
    contact = contact & (foot_velocity.norm(dim=-1) < contact_speed) & (support_id >= 0)
    body = torch.cat(((position[..., 1:, :] - horizontal[..., None, :]).flatten(-2),
                      matrix_to_6d(rotation).flatten(-2), velocity.flatten(-2),
                      contact.to(position.dtype)), -1)
    return root, body


class Statistics(nn.Module):
    """Per-channel population statistics. No per-step CPU reductions."""
    def __init__(self, dim):
        super().__init__()
        self.register_buffer("mean", torch.zeros(dim))
        self.register_buffer("variance", torch.ones(dim))

    def normalize(self, value):
        return (value - self.mean) * torch.rsqrt(self.variance + 1e-5)

    def denormalize(self, value):
        return value * torch.sqrt(self.variance + 1e-5) + self.mean

    @torch.no_grad()
    def fit(self, value):
        variance, mean = torch.var_mean(value.float().reshape(-1, self.mean.numel()),
                                        dim=0, correction=0)
        self.mean.copy_(mean)
        self.variance.copy_(variance)


class MotionStatistics(nn.Module):
    def __init__(self, config=None):
        super().__init__()
        self.local = config is not None and config.local
        self.contact_head = config.contact_head if config is not None else "raw_mse"
        self.root = Statistics(ROOT_DIM)
        self.condition = Statistics(COND_DIM)
        self.body = Statistics(BODY_DIM)
        self.joint = Statistics(27)
        if self.local:
            self.pose = Statistics(33)
            self.endpoints = Statistics(36)

    def explicit(self, root, body):
        return torch.cat((self.root.normalize(root), self.body.normalize(body)), -1)
