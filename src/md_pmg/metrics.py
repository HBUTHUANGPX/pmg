"""Detached diagnostics. Reuse predicted FK; never sample or change RNG."""

import math
import torch

from .features import (POSITION, ROTATION, CONTACT, horizontal_position,
                       rotation_6d_to_matrix, wrap)
from .skeleton import JOINT_NAMES


MOTION_NAMES = (
    "train/joint/mae_deg", "train/joint/waist_mae_deg",
    "train/joint/arms_mae_deg", "train/joint/legs_mae_deg",
    "train/joint/limit_violation_fraction", "train/dynamics/joint_velocity_mae_deg_s",
    "train/geometry/fk_mpjpe_mm", "train/geometry/root_rotation_mae_deg",
    "train/geometry/link_rotation_mae_deg", "train/contact/accuracy",
    "train/contact/predicted_fraction", "train/contact/reference_fraction",
    "train/contact/true_positive_fraction", "train/dynamics/foot_slip_m_s",
    "train/dynamics/reference_foot_slip_m_s",
    *(f"train/joint_detail/{name}_mae_deg" for name in JOINT_NAMES),
)

HEADING_DYNAMICS_NAMES = (
    "actual_heading_velocity_mae_deg_s",
    "actual_heading_acceleration_mae_deg_s2",
    "actual_heading_seam_error_deg",
    "actual_heading_seam_velocity_error_deg_s",
    "actual_heading_speed_deg_s",
    "reference_heading_speed_deg_s",
)

GENERATOR_NAMES = MOTION_NAMES + (
    "train/geometry/actual_heading_mae_deg",
    "train/dynamics/joint_seam_velocity_mae_deg_s",
    "train/dynamics/joint_seam_predicted_speed_deg_s",
    "train/dynamics/joint_seam_reference_speed_deg_s",
) + tuple(f"train/dynamics/{name}" for name in HEADING_DYNAMICS_NAMES)


@torch.no_grad()
def heading_dynamics_metrics(actual, target, history, valid, fps):
    """Include the true-history boundary; compare motion to reference dynamics."""
    def velocity(angle):
        joined = torch.cat((history[:, -2:], angle), 1)
        return wrap(joined[:, 1:]-joined[:, :-1])*fps*180/math.pi
    prediction, reference = velocity(actual), velocity(target)
    def mean(value, mask=valid):
        return torch.where(mask, value, 0.).sum()/mask.sum().clamp_min(1)
    error = (prediction[:, -actual.shape[1]:]-reference[:, -actual.shape[1]:]).abs()
    acceleration_error = (
        (prediction[:, 1:]-prediction[:, :-1])
        -(reference[:, 1:]-reference[:, :-1])).abs()*fps
    seam = wrap(actual[:, 0]-target[:, 0]).abs()*180/math.pi
    seam = torch.where(valid[:, 0], seam, 0.).sum()/valid[:, 0].sum().clamp_min(1)
    acceleration_valid = (torch.cat((valid[:, :1], valid[:, 1:] & valid[:, :-1]), 1)
                          if history.shape[1] >= 2 else valid[:, 1:] & valid[:, :-1])
    return torch.stack((mean(error), mean(acceleration_error, acceleration_valid), seam, seam*fps,
                        mean(prediction[:, -actual.shape[1]:].abs()),
                        mean(reference[:, -actual.shape[1]:].abs())))


@torch.no_grad()
def motion_metrics(motion, body, q, root, support, valid, skeleton, fps, truth_geometry=None):
    valid_count = valid.sum().clamp_min(1)
    def mean(x, mask=valid):
        expanded = mask.reshape(*mask.shape, *([1]*(x.ndim-mask.ndim)))
        count = valid_count if mask is valid else mask.sum().clamp_min(1)
        return torch.where(expanded, x, 0.).sum() / (
            count*(x.numel()//mask.numel()))

    error = (motion.joint_pos.detach()-q).abs()*(180/math.pi)
    per_joint = torch.where(valid[..., None], error, 0.).sum((0, 1))/valid_count
    lower, upper = skeleton.limits.unbind(-1)
    violation = ((motion.joint_pos < lower) | (motion.joint_pos > upper)).float()
    pairs = valid[:, 1:] & valid[:, :-1]
    velocity_error = ((motion.joint_pos[:, 1:]-motion.joint_pos[:, :-1])
                      -(q[:, 1:]-q[:, :-1])).abs()*(fps*180/math.pi)
    if truth_geometry is None:
        truth_position = body[..., POSITION].reshape(*body.shape[:2], 31, 3)
        truth_position = truth_position + horizontal_position(root[..., :3])[..., None, :]
        truth_rotation = rotation_6d_to_matrix(body[..., ROTATION].reshape(*body.shape[:2], 32, 6))
    else:
        truth_position, truth_rotation = truth_geometry
    position_error = (motion.position[..., 1:28, :]-truth_position[..., :27, :]).norm(dim=-1)*1000
    relative = motion.rotation.transpose(-1, -2) @ truth_rotation
    angle = ((relative.diagonal(dim1=-2, dim2=-1).sum(-1)-1)/2).clamp(-1, 1).acos()*(180/math.pi)
    prediction, truth = motion.body[..., CONTACT] > .5, body[..., CONTACT] > .5
    contact_pair = truth[:, 1:] & truth[:, :-1] & (support[:, 1:] == support[:, :-1])
    contact_pair &= pairs[..., None]

    def slip(feet):
        speed = (feet[:, 1:]-feet[:, :-1]).norm(dim=-1)*fps
        # Same per-sample convention as the loss: no contact contributes zero.
        return (torch.where(contact_pair, speed, 0.).sum((1, 2)) /
                contact_pair.sum((1, 2)).clamp_min(1)).mean()

    main = torch.stack((
        per_joint.mean(), per_joint[:3].mean(), per_joint[3:15].mean(), per_joint[15:].mean(),
        mean(violation), mean(velocity_error, pairs), mean(position_error),
        mean(angle[..., 0]), mean(angle[..., 1:28]), mean((prediction == truth).float()),
        mean(prediction.float()), mean(truth.float()), mean((prediction & truth).float()),
        slip(motion.position[..., 28:, :]), slip(truth_position[..., 27:, :]),
    ))
    return torch.cat((main, per_joint))


@torch.no_grad()
def generator_metrics(motion, batch, request, stats, skeleton, fps, truth_geometry=None):
    """Generator diagnostics, including physical heading and joint seam errors."""
    common = motion_metrics(
        motion, batch["body"], batch["q"], batch["root"], batch["support_id"],
        request.generation_valid, skeleton, fps, truth_geometry)
    valid = request.generation_valid
    valid_count = valid.sum().clamp_min(1)
    hips = motion.position[:, :, 16, :]-motion.position[:, :, 22, :]
    actual_heading = torch.atan2(hips[..., 0], -hips[..., 1])
    if stats.local:
        from .local_motion import heading
        actual_heading = heading(motion.rotation[..., 0, :, :])
    reference_heading = torch.atan2(batch["root"][..., 4], batch["root"][..., 3])
    heading_error = wrap(actual_heading-reference_heading).abs()
    actual_heading_mae = (
        torch.where(valid, heading_error, 0.).sum()/valid_count
        * 180/math.pi)

    history_q = batch["history_q"]
    if history_q.ndim == 3:
        history_q = history_q[:, -1]
    first_valid = valid[:, 0]
    scale = fps*180/math.pi
    predicted_velocity = (motion.joint_pos[:, 0]-history_q)*scale
    reference_velocity = (batch["q"][:, 0]-history_q)*scale
    first_count = first_valid.sum().clamp_min(1)*predicted_velocity.shape[-1]
    seam_error = (torch.where(first_valid[:, None],
                              (predicted_velocity-reference_velocity).abs(), 0.)
                  .sum()/first_count)
    predicted_speed = (torch.where(first_valid[:, None],
                                   predicted_velocity.abs(), 0.)
                       .sum()/first_count)
    reference_speed = (torch.where(first_valid[:, None],
                                   reference_velocity.abs(), 0.)
                       .sum()/first_count)
    extras = torch.stack((
        actual_heading_mae,
        seam_error,
        predicted_speed,
        reference_speed,
    )).to(device=common.device, dtype=common.dtype)
    history_root = stats.root.denormalize(request.history_root)
    history_angle = torch.atan2(history_root[..., 4], history_root[..., 3])
    dynamics = heading_dynamics_metrics(actual_heading, reference_heading, history_angle, valid, fps)
    return torch.cat((common, extras, dynamics)).detach()


@torch.no_grad()
def fsq_histogram(z, valid, levels):
    """Per-dimension scalar counts; sum across microbatches/ranks before ratios."""
    dim = z.shape[-1]
    codes = (z.detach().float()*(levels//2)).round().long() + levels//2
    codes = codes.clamp(0, levels-1)
    index = codes + torch.arange(dim, device=z.device)*levels
    counts = torch.zeros(dim*levels, device=z.device)
    counts.scatter_add_(0, index.flatten(),
                        valid[..., None].expand_as(codes).flatten().float())
    return counts.reshape(dim, levels)


@torch.no_grad()
def fsq_summary(counts):
    levels = counts.shape[-1]
    p = counts/counts.sum(-1, keepdim=True).clamp_min(1)
    entropy = -(p*p.clamp_min(1e-12).log()).sum(-1)
    grid = (torch.arange(levels, device=counts.device)-levels//2)/(levels//2)
    mean = (p*grid).sum(-1)
    variance = (p*grid.square()).sum(-1)-mean.square()
    return {
        "train/fsq/level_usage_fraction": (counts > 0).float().mean(),
        "train/fsq/effective_levels": entropy.exp().mean(),
        "train/fsq/saturated_scalar_fraction": (counts[:, 0].sum()+counts[:, -1].sum())/counts.sum().clamp_min(1),
        "train/fsq/scalar_variance": variance.mean(),
    }
