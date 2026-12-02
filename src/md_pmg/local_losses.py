"""Joint-local objectives. One predicted FK, cached truth, physical derivatives."""

import torch
from torch.nn import functional as F
from .features import ROTATION, CONTACT, rotation_6d_to_matrix, horizontal_position
from .joint_motion import decode_joints
from .local_motion import body_pose, relative_geometry, explicit, remove_heading
from .losses import mean_valid, mean_per_sample, huber, root_dynamics


def objectives(decoded, root, body, q, stats, skeleton, valid, support, fps,
               previous=None, history_q=None):
    motion = decode_joints(decoded, root, stats, skeleton)
    target_pose = body_pose(body, q)
    truth_r = rotation_6d_to_matrix(body[..., ROTATION].reshape(*body.shape[:2], 32, 6))
    truth_p = body[..., :93].reshape(*body.shape[:2], 31, 3)
    # Truth root position cancels in full-Root-relative geometry. Use zero origin.
    truth_p = torch.cat((torch.zeros_like(truth_p[..., :1, :]),
                        truth_p + horizontal_position(root[..., :3])[..., None, :]
                        - root[..., None, :3]), -2)
    pred_p, pred_r = relative_geometry(motion.position, motion.rotation)
    truth_p, local_r = relative_geometry(truth_p, truth_r)
    physical_pose = stats.pose.denormalize(decoded[..., :33].float())
    tilt = remove_heading(rotation_6d_to_matrix(physical_pose[..., 27:33]))
    target_tilt = rotation_6d_to_matrix(target_pose[..., 27:33])
    pred_q, ref_q = motion.joint_pos, q
    pair_valid = valid[:, 1:] & valid[:, :-1]
    if history_q is not None:
        pred_q = torch.cat((history_q[:, -1:], pred_q), 1)
        ref_q = torch.cat((history_q[:, -1:], ref_q), 1)
        pair_valid = torch.cat((valid[:, :1], pair_valid), 1)
    velocity_error = ((pred_q[:, 1:]-pred_q[:, :-1])-(ref_q[:, 1:]-ref_q[:, :-1]))*fps
    feet = motion.position[..., 28:, :]
    contact = body[..., CONTACT] > .5
    foot_valid = valid
    if previous is not None:
        prev_p, prev_c, prev_s = previous
        feet = torch.cat((prev_p[:, None], feet), 1)
        contact = torch.cat((prev_c[:, None], contact), 1)
        support = torch.cat((prev_s[:, None], support), 1)
        foot_valid = torch.cat((valid[:, :1], valid), 1)
    gate = contact[:, 1:] & contact[:, :-1] & (support[:, 1:] == support[:, :-1])
    gate &= (support[:, 1:] >= 0) & (foot_valid[:, 1:] & foot_valid[:, :-1])[..., None]
    speed = (feet[:, 1:]-feet[:, :-1]).norm(dim=-1)*fps
    contact_error = (F.binary_cross_entropy_with_logits(decoded[..., 33:37], body[..., CONTACT], reduction="none")
                     if stats.contact_head == "logit_bce" else
                     (decoded[..., 33:37]-body[..., CONTACT]).square())
    terms = dict(
        reconstruction=mean_valid(contact_error, valid),
        joint=mean_valid((decoded[..., :27]-stats.pose.normalize(target_pose)[..., :27]).square(), valid),
        root_rotation=mean_valid((tilt-target_tilt).square().sum((-1, -2))/6, valid),
        fk_position=mean_valid(((pred_p[..., 1:28, :]-truth_p[..., 1:28, :])/.1).square(), valid),
        fk_rotation=mean_valid((pred_r[..., 1:28, :, :]-local_r[..., 1:28, :, :]).square().sum((-1, -2))/6, valid),
        joint_velocity=mean_valid(huber(velocity_error), pair_valid),
        sliding=mean_per_sample(speed, gate),
        velocity_consistency=decoded.new_zeros(()),
    )
    return motion, terms


def weighted(terms, weights):
    return terms["reconstruction"] + sum(
        getattr(weights, key)*terms[key] for key in
        ("joint", "root_rotation", "fk_position", "fk_rotation", "joint_velocity"))


def tokenizer_loss(decoded, body, root, support, valid, stats, skeleton, weights, fps,
                   q, diagnostics):
    motion, terms = objectives(decoded, root, body, q, stats, skeleton, valid, support, fps)
    # Isotropic errors are invariant under a shared GT first-frame rigid transform.
    # Reuse full FK in the common window frame, never each frame's Root-local FK.
    terms["anchor_position"] = decoded.new_zeros(())
    terms["anchor_rotation"] = decoded.new_zeros(())
    if weights.anchor_position:
        truth_p = body[..., :93].reshape(*body.shape[:2], 31, 3)
        truth_p = truth_p + horizontal_position(root[..., :3])[..., None, :]
        terms["anchor_position"] = mean_valid(((motion.position[..., 1:28, :]-truth_p[..., :27, :])/.1).square(), valid)
    if weights.anchor_rotation:
        truth_r = rotation_6d_to_matrix(body[..., ROTATION].reshape(*body.shape[:2], 32, 6))
        terms["anchor_rotation"] = mean_valid((motion.rotation[..., 1:28, :, :]-truth_r[..., 1:28, :, :]).square().sum((-1, -2))/6, valid)
    if diagnostics is not None:
        from .metrics import motion_metrics
        diagnostics.append(motion_metrics(motion, body, q, root, support, valid, skeleton, fps))
    return (weighted(terms, weights)+weights.sliding*terms["sliding"]
            +weights.anchor_position*terms["anchor_position"]
            +weights.anchor_rotation*terms["anchor_rotation"]), terms


def generator_loss(pred_root, pred_latent, decoded, batch, request, stats, skeleton,
                   scene_geometry, surface, weights, fps, step, diagnostics):
    valid = request.generation_valid
    root = stats.root.denormalize(pred_root.float())
    # Root-local FK target must use GT height, not the predicted trajectory height.
    motion, terms = objectives(decoded, batch["root"], batch["body"], batch["q"], stats,
                               skeleton, valid, batch["support_id"], fps,
                               history_q=batch["history_q"])
    # Reuse that FK with the Root branch's position and heading for execution geometry.
    from .local_motion import heading_matrix
    delta = torch.atan2(root[..., 4], root[..., 3])-torch.atan2(batch["root"][..., 4], batch["root"][..., 3])
    transform = heading_matrix(delta)
    motion.position = (transform[..., None, :, :] @
                       (motion.position-batch["root"][..., None, :3])[..., None]).squeeze(-1)+root[..., None, :3]
    motion.rotation = transform[..., None, :, :] @ motion.rotation
    from .features import matrix_to_6d
    motion.body = torch.cat(((motion.position[..., 1:, :]-horizontal_position(root[..., :3])[..., None, :]).flatten(-2),
                             matrix_to_6d(motion.rotation).flatten(-2),
                             motion.body[..., 285:]), -1)
    # Sliding uses executed geometry, including the history boundary.
    feet = torch.cat((batch["previous"][0][:, None], motion.position[..., 28:, :]), 1)
    contact = torch.cat((batch["previous"][1][:, None], batch["body"][..., CONTACT] > .5), 1)
    support = torch.cat((batch["previous"][2][:, None], batch["support_id"]), 1)
    gate = contact[:, 1:] & contact[:, :-1] & (support[:, 1:] == support[:, :-1]) & (support[:, 1:] >= 0)
    gate &= valid[..., None]
    terms["sliding"] = mean_per_sample((feet[:, 1:]-feet[:, :-1]).norm(dim=-1)*fps, gate)
    terms["root"] = mean_valid(huber(pred_root-stats.root.normalize(batch["root"])), valid)
    terms["latent"] = mean_valid(huber(pred_latent-batch["latent"]), valid.reshape(valid.shape[0], -1, 4).all(-1))
    predicted = explicit(root, motion.body, motion.joint_pos, stats)
    known = request.known[:, :valid.shape[1]] & valid[..., None]
    terms["goal"] = mean_per_sample((predicted-request.conditions[:, :valid.shape[1]]).abs(), known)
    history = stats.root.denormalize(request.history_root)
    terms["velocity"], terms["acceleration"] = root_dynamics(root, batch["root"], history, valid, fps)
    terms["joint_seam"] = mean_valid(huber((motion.joint_pos[:, 0]-batch["q"][:, 0])*fps), valid[:, 0])
    terms["body"] = decoded.new_zeros(())  # q/tilt already supervised, no duplicate body loss.
    terms["heading"] = decoded.new_zeros(())  # heading now comes from Root by construction.
    penetration = decoded.new_zeros(())
    if weights.penetration:
        points = surface(motion.position, motion.rotation)
        points = torch.einsum("btpc,bcd->btpd", points+batch["origin"][:, None, None], batch["yaw"])
        penetration = mean_valid(((-scene_geometry.distance(points, batch["scene_id"])-.005).clamp_min(0)/.05).square().mean(-1), valid)
    terms["penetration"] = penetration
    if diagnostics is not None:
        from .metrics import generator_metrics
        diagnostics.append(generator_metrics(motion, batch, request, stats, skeleton, fps))
    ramp = min(1., step/max(weights.auxiliary_warmup, 1))
    root_channels, latent_channels = pred_root.shape[-1]*4, pred_latent.shape[-1]
    total_channels = root_channels+latent_channels
    total = (weighted(terms, weights)+root_channels/total_channels*terms["root"]+latent_channels/total_channels*terms["latent"]+terms["goal"]
             +weights.velocity*terms["velocity"]+weights.acceleration*terms["acceleration"]
             +weights.joint_seam*terms["joint_seam"]
             +ramp*(weights.sliding*terms["sliding"]+weights.penetration*penetration))
    return total, terms
