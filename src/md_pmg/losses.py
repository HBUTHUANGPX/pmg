"""All physical loss arithmetic uses FP32 and the same generated Root path."""

import torch
from torch.nn import functional as F
from .features import (POSITION, ROTATION, VELOCITY, CONTACT, rotation_6d_to_matrix,
                       forward_difference, wrap, horizontal_position)
from .joint_motion import JOINT, MOTION_CHANNELS, decode_joints, joint_target


def mean_valid(value, valid):
    weight = valid.reshape(*valid.shape, *([1] * (value.ndim-valid.ndim)))
    count = valid.sum() * (value.numel() // valid.numel())
    return torch.where(weight, value, 0.).sum() / count.clamp_min(1)


def mean_per_sample(value, valid):
    """Normalize sparse supervision per sample, then average samples.

    This keeps the objective independent of microbatch and rank partitioning.
    A sample with no known/contact entries contributes zero.
    """
    weight = valid.reshape(*valid.shape, *([1] * (value.ndim-valid.ndim)))
    count = valid.flatten(1).sum(1) * (value.numel() // valid.numel())
    return (torch.where(weight, value, 0.).flatten(1).sum(1) / count.clamp_min(1)).mean()


def huber(value):
    return F.smooth_l1_loss(value, torch.zeros_like(value), reduction="none")


def root_dynamics(predicted, target, history, valid, fps):
    def derive(root):
        p = root[..., :3]
        angle = torch.atan2(root[..., 4], root[..., 3])
        v = (p[:, 1:]-p[:, :-1])*fps
        omega = wrap(angle[:, 1:]-angle[:, :-1])*fps
        return v[:, 1:], omega[:, 1:], (v[:, 1:]-v[:, :-1])*fps, wrap(
            angle[:, 2:]-angle[:, 1:-1])-wrap(angle[:, 1:-1]-angle[:, :-2])
    pd = derive(torch.cat((history[:, -2:], predicted), 1))
    gt = derive(torch.cat((history[:, -2:], target), 1))
    velocity = mean_valid(huber(pd[0]-gt[0]), valid) + mean_valid(huber(pd[1]-gt[1]), valid)
    acceleration = mean_valid(huber((pd[2]-gt[2])/10), valid)
    acceleration += mean_valid(huber((pd[3]-gt[3])*fps*fps/10), valid)
    return velocity, acceleration


def decode_geometry(root, body, skeleton):
    rotations = rotation_6d_to_matrix(body[..., ROTATION].reshape(*body.shape[:2], 32, 6))
    fk = skeleton.free_positions(root[..., :3], rotations)
    horizontal = horizontal_position(root[..., :3])
    direct = body[..., POSITION].reshape(*body.shape[:2], 31, 3) + horizontal[..., None, :]
    return fk, rotations, direct


def motion_auxiliary(fk, body, target_body, support_id, valid, fps, previous=None):
    channel = body[..., VELOCITY].reshape(*body.shape[:2], 32, 3)
    velocity = forward_difference(fk, fps, valid.sum(1))
    consistency = mean_valid(huber(channel-velocity), valid)
    feet = fk[..., 28:, :]
    contact = target_body[..., CONTACT] > .5
    if previous is not None:
        prev_feet, prev_contact, prev_support = previous
        feet = torch.cat((prev_feet[:, None], feet), 1)
        contact = torch.cat((prev_contact[:, None], contact), 1)
        support_id = torch.cat((prev_support[:, None], support_id), 1)
        valid = torch.cat((torch.ones_like(valid[:, :1]), valid), 1)
    weights = contact[:, 1:] & contact[:, :-1] & (support_id[:, 1:] == support_id[:, :-1])
    weights &= (valid[:, 1:] & valid[:, :-1])[..., None]
    speed = ((feet[:, 1:]-feet[:, :-1])*fps).norm(dim=-1)
    sliding = mean_per_sample(speed, weights)
    return consistency, sliding


def joint_objectives(motion, decoded, body, target_q, root, stats, valid, geometry=None):
    """Ground truth comes from cached FK features; never run truth FK per step."""
    joint = mean_valid((decoded[..., JOINT].float()-stats.joint.normalize(target_q)).square(), valid)
    truth_rotation = rotation_6d_to_matrix(body[..., ROTATION].reshape(*body.shape[:2], 32, 6))
    rotation_error = (motion.rotation-truth_rotation).square().sum((-1, -2))/6
    root_rotation = mean_valid(rotation_error[..., 0], valid)
    fk_rotation = mean_valid(rotation_error[..., 1:28], valid)
    horizontal = horizontal_position(root[..., :3])
    truth_position = body[..., POSITION].reshape(*body.shape[:2], 31, 3) + horizontal[..., None, :]
    if geometry is not None:
        geometry.append((truth_position, truth_rotation))
    fk_position = mean_valid(((motion.position[..., 1:28, :]-truth_position[..., :27, :])/.1).square(), valid)
    return dict(joint=joint, root_rotation=root_rotation,
                fk_position=fk_position, fk_rotation=fk_rotation)


def tokenizer_loss(decoded, condition, body, root, support_id, valid, stats, skeleton, weights, fps,
                   *, target_q, diagnostics=None):
    if stats.local:
        from .local_losses import tokenizer_loss as local_loss
        return local_loss(decoded, body, root, support_id, valid, stats, skeleton, weights,
                          fps, target_q, diagnostics)
    target = joint_target(condition, body, target_q, stats)
    auxiliary_error = torch.cat((decoded[..., :4].float()-target[..., :4],
                                 decoded[..., MOTION_CHANNELS].float()-target[..., MOTION_CHANNELS]), -1)
    reconstruction = mean_valid(auxiliary_error.square(), valid)
    motion = decode_joints(decoded, root, stats, skeleton)
    geometry = [] if diagnostics is not None else None
    terms = joint_objectives(motion, decoded, body, target_q, root, stats, valid, geometry)
    if diagnostics is not None:
        from .metrics import motion_metrics
        diagnostics.append(motion_metrics(motion, body, target_q, root, support_id,
                                          valid, skeleton, fps, geometry[0]))
    consistency, sliding = motion_auxiliary(motion.position, motion.body, body, support_id, valid, fps)
    total = (reconstruction + sum(getattr(weights, key)*value for key, value in terms.items())
             + weights.velocity_consistency*consistency + weights.sliding*sliding)
    return total, dict(reconstruction=reconstruction, **terms,
                       velocity_consistency=consistency, sliding=sliding)


def generator_loss(pred_root, pred_latent, decoded, batch, request, stats, skeleton,
                   scene_geometry, surface, weights, fps, step, *, diagnostics=None):
    """batch contains physical truth, scene id, and network->scene transform."""
    if stats.local:
        from .local_losses import generator_loss as local_loss
        return local_loss(pred_root, pred_latent, decoded, batch, request, stats, skeleton,
                          scene_geometry, surface, weights, fps, step, diagnostics)
    valid = request.generation_valid
    root = stats.root.denormalize(pred_root.float())
    motion = decode_joints(decoded, root, stats, skeleton)
    body = motion.body
    root_loss = mean_valid(huber(pred_root.float()-stats.root.normalize(batch["root"])), valid)
    latent_loss = mean_valid(huber(pred_latent.float()-batch["latent"]),
                             valid.reshape(valid.shape[0], -1, 4).all(-1))
    normalized_body = stats.body.normalize(body)
    body_loss = mean_valid((normalized_body-stats.body.normalize(batch["body"])).abs(), valid)
    explicit = torch.cat((pred_root.float(), normalized_body), -1)
    known = request.known[:, :valid.shape[1]] & valid[..., None]
    goal = mean_per_sample((explicit-request.conditions[:, :valid.shape[1]]).abs(), known)
    fk, rotation = motion.position, motion.rotation
    geometry = [] if diagnostics is not None else None
    joint_terms = joint_objectives(motion, decoded, batch["body"], batch["q"],
                                  batch["root"], stats, valid, geometry)
    if diagnostics is not None:
        from .metrics import generator_metrics
        diagnostics.append(generator_metrics(motion, batch, request, stats, skeleton,
                                             fps, geometry[0]))
    hips = fk[..., 16, :] - fk[..., 22, :]
    actual_heading = F.normalize(torch.stack((-hips[..., 1], hips[..., 0]), -1), dim=-1)
    heading = mean_valid((actual_heading-batch["root"][..., 3:5]).square().sum(-1), valid)
    history_q = batch["history_q"]
    joint_seam = mean_valid(
        huber(((motion.joint_pos[:, 0]-history_q[:, -1])
               -(batch["q"][:, 0]-history_q[:, -1]))*fps), valid[:, 0])
    history = stats.root.denormalize(request.history_root)
    velocity, acceleration = root_dynamics(root, batch["root"], history, valid, fps)
    consistency, sliding = motion_auxiliary(fk, body, batch["body"], batch["support_id"],
                                           valid, fps, batch["previous"])
    penetration = root.new_zeros(())
    if weights.penetration:
        points = surface(fk, rotation)
        # Undo only window augmentation to query the matching cached scene.
        points = torch.einsum("btpc,bcd->btpd", points + batch["origin"][:, None, None], batch["yaw"])
        distance = scene_geometry.distance(points, batch["scene_id"])
        penalty = ((-distance-.005).clamp_min(0)/.05).square().mean(-1)
        penetration = mean_valid(penalty, valid)
    ramp = min(1., step/max(weights.auxiliary_warmup, 1))
    root_channels, latent_channels = pred_root.shape[-1]*4, pred_latent.shape[-1]
    total_channels = root_channels+latent_channels
    total = (root_channels/total_channels*root_loss + latent_channels/total_channels*latent_loss + body_loss + goal
             + sum(getattr(weights, key)*value for key, value in joint_terms.items())
             + weights.velocity*velocity + weights.acceleration*acceleration
             + weights.heading*heading + weights.joint_seam*joint_seam
             + ramp*(weights.velocity_consistency*consistency + weights.sliding*sliding
                     + weights.penetration*penetration))
    return total, dict(root=root_loss, latent=latent_loss, body=body_loss, goal=goal, **joint_terms,
                       velocity=velocity, acceleration=acceleration, velocity_consistency=consistency,
                       sliding=sliding, penetration=penetration,
                       heading=heading, joint_seam=joint_seam)
