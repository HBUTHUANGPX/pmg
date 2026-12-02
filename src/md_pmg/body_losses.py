"""Body-only objectives on top of an independently executed Root path."""

from dataclasses import dataclass

import torch

from . import local_losses
from .features import (CONTACT, horizontal_position, matrix_to_6d,
                       rotation_6d_to_matrix)
from .local_motion import body_pose, explicit, heading_matrix, remove_heading
from .losses import huber, mean_per_sample, mean_valid


@dataclass
class BodyLossConfig:
    latent: float = 1.
    joint: float = 1.
    root_rotation: float = 4.
    fk_position: float = .5
    fk_rotation: float = .5
    joint_velocity: float = .1
    reconstruction: float = 1.
    goal: float = .1
    joint_seam: float = .1
    tilt_seam: float = .1
    sliding: float = .01
    penetration: float = .01
    auxiliary_warmup: int = 1000
    geometry_max_time: int = 2


AUXILIARY_TERMS = (
    "joint", "root_rotation", "fk_position", "fk_rotation", "joint_velocity",
    "reconstruction", "goal", "joint_seam", "tilt_seam", "sliding", "penetration",
)
LOG_TERMS = ("latent",) + AUXILIARY_TERMS + ("ramp",)


def _latent_patch_valid(valid):
    return valid.reshape(valid.shape[0], -1, 4).all(-1)


def _physical_valid(valid, time, maximum):
    if time is None:
        return valid
    return valid & (time.reshape(-1, 1) <= maximum)


def _transport(motion, target_root, root_path):
    """Rigidly move the one predicted FK from GT Root to the executed Root."""
    target_angle = torch.atan2(target_root[..., 4], target_root[..., 3])
    actual_angle = torch.atan2(root_path[..., 4], root_path[..., 3])
    turn = heading_matrix(actual_angle-target_angle)
    position = (turn[..., None, :, :] @
                (motion.position-target_root[..., None, :3])[..., None]).squeeze(-1)
    position = position+root_path[..., None, :3]
    rotation = turn[..., None, :, :] @ motion.rotation
    horizontal = horizontal_position(root_path[..., :3])
    body = torch.cat((
        (position[..., 1:, :]-horizontal[..., None, :]).flatten(-2),
        matrix_to_6d(rotation).flatten(-2),
        motion.body[..., 285:],
    ), -1)
    motion.position, motion.rotation, motion.body = position, rotation, body
    return motion


def _joint_seam(joint_pos, q, history_q, reference_history_q, valid, fps):
    predicted_v0 = (joint_pos[:, 0]-history_q[:, -1])*fps
    predicted_vpast = (history_q[:, -1]-history_q[:, -2])*fps
    reference_v0 = (q[:, 0]-reference_history_q[:, -1])*fps
    reference_vpast = (reference_history_q[:, -1]-reference_history_q[:, -2])*fps
    error = (predicted_v0-predicted_vpast)-(reference_v0-reference_vpast)
    return mean_valid(huber(error), valid[:, 0])


def _tilt_seam(decoded, body, q, history_rotation, reference_history_rotation,
               stats, valid):
    pose = stats.pose.denormalize(decoded[..., :33].float())
    predicted = remove_heading(rotation_6d_to_matrix(pose[..., 27:33]))
    target = rotation_6d_to_matrix(body_pose(body, q)[..., 27:33])
    actual_last = remove_heading(history_rotation[:, -1])[:, None]
    actual_past = remove_heading(history_rotation[:, -2])[:, None]
    reference_last = remove_heading(reference_history_rotation[:, -1])[:, None]
    reference_past = remove_heading(reference_history_rotation[:, -2])[:, None]
    predicted_change = (predicted-actual_last)-(actual_last-actual_past)
    reference_change = (target-reference_last)-(reference_last-reference_past)
    error = huber(predicted_change-reference_change).sum((-1, -2))/9
    return mean_valid(error[:, 0], valid[:, 0])


def body_loss(pred_latent, decoded, root_path, batch, request, stats, skeleton,
              scene_geometry, surface, weights, fps, step, time=None,
              diagnostics=None, geometry_index=None):
    """Supervise a frozen-decoder Body output against an executed Root path."""
    valid = request.generation_valid[:, :root_path.shape[1]]
    latent_valid = _latent_patch_valid(valid)
    terms = {"latent": mean_valid(
        huber(pred_latent-batch["latent"]), latent_valid)}

    # This is the sole FK evaluation. It also supplies q, tilt, contact and the
    # Root-relative targets used below.
    motion, motion_terms = local_losses.objectives(
        decoded, batch["root"], batch["body"], batch["q"], stats, skeleton,
        valid, batch["support_id"], fps, previous=batch["previous"],
        history_q=batch["history_q"])
    terms.update(motion_terms)
    terms.pop("velocity_consistency")

    # The boundary belongs to joint_seam below, not to interior continuity.
    pair_valid = valid[:, 1:] & valid[:, :-1]
    interior_velocity = (
        (motion.joint_pos[:, 1:]-motion.joint_pos[:, :-1])
        -(batch["q"][:, 1:]-batch["q"][:, :-1]))*fps
    terms["joint_velocity"] = mean_valid(huber(interior_velocity), pair_valid)

    # Frozen Root ownership ends here. Detach is defensive: the caller normally
    # supplies a detached path, and the input tensor is not modified.
    executed_root = root_path.detach()
    _transport(motion, batch["root"], executed_root)

    predicted = explicit(executed_root, motion.body, motion.joint_pos, stats)
    goal_known = request.known[:, :root_path.shape[1]].clone()
    goal_known[..., :5] = False
    goal_known &= valid[..., None]
    terms["goal"] = mean_per_sample(
        (predicted-request.conditions[:, :root_path.shape[1]]).abs(), goal_known)

    terms["joint_seam"] = _joint_seam(
        motion.joint_pos, batch["q"], batch["history_q"],
        batch["reference_history_q"], valid, fps)
    terms["tilt_seam"] = _tilt_seam(
        decoded, batch["body"], batch["q"], batch["history_rotation"],
        batch["reference_history_rotation"], stats, valid)

    physical_valid = _physical_valid(
        valid, time, weights.geometry_max_time)
    previous_feet, previous_contact, previous_support = batch["previous"]
    feet = torch.cat((previous_feet[:, None], motion.position[..., 28:, :]), 1)
    contact = torch.cat(
        (previous_contact[:, None], batch["body"][..., CONTACT] > .5), 1)
    support = torch.cat((previous_support[:, None], batch["support_id"]), 1)
    gate = (contact[:, 1:] & contact[:, :-1]
            & (support[:, 1:] == support[:, :-1]))
    gate &= (support[:, 1:] >= 0) & (support[:, :-1] >= 0)
    gate &= physical_valid[..., None]
    terms["sliding"] = mean_per_sample(
        (feet[:, 1:]-feet[:, :-1]).norm(dim=-1)*fps, gate)

    terms["penetration"] = decoded.new_zeros(())
    if weights.penetration and surface is not None and scene_geometry is not None:
        if geometry_index is None:
            position, rotation = motion.position, motion.rotation
            origin, yaw, scene_ids = batch["origin"], batch["yaw"], batch["scene_id"]
            mask = physical_valid
        else:
            position = motion.position.index_select(0, geometry_index)
            rotation = motion.rotation.index_select(0, geometry_index)
            origin = batch["origin"].index_select(0, geometry_index)
            yaw = batch["yaw"].index_select(0, geometry_index)
            scene_ids = batch["scene_id"].index_select(0, geometry_index)
            mask = physical_valid.index_select(0, geometry_index)
        # Shape-only branch: zero selected rows need no surface/query allocation.
        if position.shape[0]:
            points = surface(position, rotation)
            points = torch.einsum("btpc,bcd->btpd", points+origin[:, None, None], yaw)
            distance = scene_geometry.distance(points, scene_ids)
            penalty = ((-distance-.005).clamp_min(0)/.05).square().mean(-1)
            terms["penetration"] = mean_valid(penalty, mask)

    ramp = min(1., max(0., float(step))/max(weights.auxiliary_warmup, 1))
    terms["ramp"] = decoded.new_tensor(ramp)
    total = weights.latent*terms["latent"]
    for name in AUXILIARY_TERMS:
        total = total+ramp*getattr(weights, name)*terms[name]
    if diagnostics is not None:
        diagnostics.append(torch.stack(
            tuple(terms[name].detach().reshape(()) for name in LOG_TERMS)))
    return total, terms
