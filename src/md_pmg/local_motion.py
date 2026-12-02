"""Robot-native v2 features; all batched coordinate arithmetic stays on-device."""

import torch
from .features import (ROTATION, matrix_to_6d, rotation_6d_to_matrix,
                       forward_difference)

POSE_DIM, EXPLICIT_DIM, OUTPUT_DIM = 33, 74, 37
END_NODES = (9, 15, 21, 27)


def heading_matrix(angle):
    c, s = angle.cos(), angle.sin()
    zero, one = torch.zeros_like(c), torch.ones_like(c)
    return torch.stack((c, -s, zero, s, c, zero, zero, zero, one), -1).reshape(
        *angle.shape, 3, 3)


def heading(rotation):
    # URDF +X is forward; world/window +Z is up.
    return torch.atan2(rotation[..., 1, 0], rotation[..., 0, 0])


def pose_features(q, root_rotation):
    tilt = remove_heading(root_rotation)
    return torch.cat((q, matrix_to_6d(tilt)), -1)


def remove_heading(rotation):
    return heading_matrix(-heading(rotation)) @ rotation


def body_pose(body, q):
    rotation = rotation_6d_to_matrix(body[..., ROTATION.start:ROTATION.start+6])
    return pose_features(q, rotation)


def relative_geometry(position, rotation):
    inverse = rotation[..., :1, :, :].transpose(-1, -2)
    p = (inverse @ (position-position[..., :1, :])[..., None]).squeeze(-1)
    return p, inverse @ rotation


def endpoints(position, rotation):
    p, r = relative_geometry(position, rotation)
    # Four fixed contiguous slices: no Python list/tensor advanced indexing.
    return torch.cat(tuple(torch.cat((p[..., node, :], matrix_to_6d(r[..., node, :, :])), -1)
                           for node in END_NODES), -1)


def canonicalize(sample):
    """Return a first-frame-local copy, retaining the existing scene-query inverse.

    local=(scene @ yaw.T)-origin; scene=(local+origin) @ yaw.
    ERP is camera-relative and unchanged. Only the frame reference is changed.
    """
    result = dict(sample)
    yaw = heading_matrix(-heading(sample["rotation"][:, 0, 0]))
    p = torch.einsum("bij,btnj->btni", yaw, sample["position"])
    origin = p[:, 0, 0].clone()
    result["position"] = p-origin[:, None, None]
    result["rotation"] = yaw[:, None, None] @ sample["rotation"]
    result["support_height"] = sample["support_height"]-origin[:, None, 2:3]
    # Compose with a previous local->scene map when recanonicalizing a sample.
    if "yaw" in sample:
        result["origin"] = origin + (yaw @ sample["origin"][..., None]).squeeze(-1)
        result["yaw"] = yaw @ sample["yaw"]
    else:
        result.update(origin=origin, yaw=yaw)
    return result


def conditions(root, fps, lengths=None):
    angle = torch.atan2(root[..., 4], root[..., 3])
    velocity = forward_difference(root[..., :3], fps, lengths)
    velocity = (heading_matrix(-angle) @ velocity[..., None]).squeeze(-1)
    rate = forward_difference(angle, fps, lengths, angular=True)
    return torch.stack((rate, velocity[..., 0], velocity[..., 1], root[..., 2]), -1)


def encoder_body(body, q, stats):
    return stats.pose.normalize(body_pose(body, q)) if stats.local else stats.body.normalize(body)


def explicit(root, body, q, stats):
    """Compact Root + joints/tilt + four full-Root-relative endpoint poses."""
    if not stats.local:
        return stats.explicit(root, body)
    p = body[..., :93].reshape(*body.shape[:2], 31, 3)
    from .features import horizontal_position
    horizontal = horizontal_position(root[..., :3])
    p = torch.cat((root[..., None, :3], p+horizontal[..., None, :]), -2)
    r = rotation_6d_to_matrix(body[..., ROTATION].reshape(*body.shape[:2], 32, 6))
    return torch.cat((stats.root.normalize(root), stats.pose.normalize(body_pose(body, q)),
                      stats.endpoints.normalize(endpoints(p, r))), -1)


def normalize_explicit(values, stats):
    return torch.cat((stats.root.normalize(values[..., :5]),
                      stats.pose.normalize(values[..., 5:38]),
                      stats.endpoints.normalize(values[..., 38:])), -1)


@torch.no_grad()
def make_local_request(tokenizer, stats, q, position, rotation, future_values, known,
                       generation_frames, erp):
    """Actual history -> request. Positions/rotations and Root conditions are scene Z-up.

    q:[N,H,27], position:[N,H,3], rotation:[N,H,3,3].
    future_values:[N,T+F,74]: Root(scene), pose(heading-free), endpoints(Root-local).
    Return request and {origin,yaw} for scene=(local+origin)@yaw.
    Always re-encode measured history; never carry context-dependent latent across replans.
    """
    from .generator import Request
    n, h = q.shape[:2]
    if not tokenizer.config.local:
        raise ValueError("make_local_request requires joint_local_v2")
    if h < 4 or h % 4 or generation_frames < 4 or generation_frames % 4:
        raise ValueError("History and generation must contain complete four-frame blocks")
    if (future_values.shape[1] < generation_frames or future_values.shape[1] % 4
            or future_values.shape[-1] != EXPLICIT_DIM or known.shape != future_values.shape):
        raise ValueError("Conditions and masks must match [N,T+F,74] and cover complete generation blocks")
    angle0 = heading(rotation[:, 0])
    yaw = heading_matrix(-angle0)
    origin = (yaw @ position[:, 0, :, None]).squeeze(-1)
    p = (yaw[:, None] @ position[..., None]).squeeze(-1)-origin[:, None]
    r = yaw[:, None] @ rotation
    angle = heading(r)
    root = torch.cat((p, angle.cos()[..., None], angle.sin()[..., None]), -1)
    values = future_values.clone()
    values[..., :3] = (yaw[:, None] @ values[..., :3, None]).squeeze(-1)-origin[:, None]
    target_angle = torch.atan2(values[..., 4], values[..., 3])-angle0[:, None]
    values[..., 3], values[..., 4] = target_angle.cos(), target_angle.sin()
    known = known.clone()
    planar = known[..., 0] & known[..., 1]
    angular = known[..., 3] & known[..., 4]
    known[..., 0], known[..., 1] = planar, planar
    known[..., 3], known[..., 4] = angular, angular
    valid = torch.ones(n, h, dtype=torch.bool, device=q.device)
    latent = tokenizer.encode(stats.pose.normalize(pose_features(q, r)), valid, standardized=True)
    values = torch.where(known, normalize_explicit(values, stats), torch.zeros_like(values))
    request = Request(stats.root.normalize(root), latent, valid, values, known,
                      torch.ones(n, generation_frames, dtype=torch.bool, device=q.device),
                      erp, q.new_zeros(n, 1, tokenizer.config.text_dim), valid[:, :1], root[:, 0, 3:5])
    return request, dict(origin=origin, yaw=yaw)
