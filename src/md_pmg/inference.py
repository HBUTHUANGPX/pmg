"""Shared preparation for offline evaluation and a later interactive frontend."""

import torch

from .features import root_conditions
from .generator import Request


def set_root_condition(values, known, frame, root, channels=None):
    """Set physical [x,y,z,cos(yaw),sin(yaw)] at explicit frame indices."""
    if channels is None:
        values[:, frame, :5] = root
        known[:, frame, :5] = True
    else:
        values[:, frame, channels] = root
        known[:, frame, channels] = True


def set_link_condition(values, known, frame, node, position=None, rotation=None, root_xy=None):
    """World link position requires the same-frame Root X/Y. No velocity invented."""
    if values.shape[-1] != 390:
        raise ValueError("Use set_local_link_condition for joint_local_v2 Root-relative endpoints")
    if position is not None:
        if node == 0 or root_xy is None:
            raise ValueError("Non-root world position needs explicit same-frame root_xy")
        offset = torch.stack((root_xy[..., 0], root_xy[..., 1], torch.zeros_like(root_xy[..., 0])), -1)
        values[:, frame, 5+(node-1)*3:5+node*3] = position-offset
        known[:, frame, 5+(node-1)*3:5+node*3] = True
        values[:, frame, 0], values[:, frame, 1] = root_xy[..., 0], root_xy[..., 1]
        known[:, frame, 0], known[:, frame, 1] = True, True
    if rotation is not None:
        from .features import matrix_to_6d
        values[:, frame, 5+93+node*6:5+93+(node+1)*6] = matrix_to_6d(rotation)
        known[:, frame, 5+93+node*6:5+93+(node+1)*6] = True


def set_local_link_condition(values, known, frame, node, position=None, rotation=None):
    """v2 endpoint position and rotation, both relative to the full Root frame."""
    from .features import matrix_to_6d
    from .local_motion import END_NODES
    start = 38 + END_NODES.index(node)*9
    if position is not None:
        values[:, frame, start:start+3] = position
        known[:, frame, start:start+3] = True
    if rotation is not None:
        values[:, frame, start+3:start+9] = matrix_to_6d(rotation)
        known[:, frame, start+3:start+9] = True


@torch.no_grad()
def make_request(tokenizer, stats, history_root, history_body, future_values, future_known,
                 generation_frames, erp, text=None, start_anchor="measured_history"):
    """Physical Z-up values in one pre-established local frame.

    Legacy representation: history-last X/Y centered; body385 and explicit390.
    joint_local_v2: history-first XYZ/heading centered; pose33 and explicit74.
    future_values and history use the SAME frame. Future times are array indices
    relative to generation start. Use make_local_request for measured scene-frame
    history rather than performing the v2 coordinate transform at the call site.
    A missing external condition is indicated only by future_known=False.
    """
    n, h = history_root.shape[:2]
    if h < 4 or h % 4 or generation_frames % 4 or generation_frames < 4:
        raise ValueError("History and generation need positive complete four-frame blocks")
    if future_values.shape[1] < generation_frames or future_values.shape[1] % 4:
        raise ValueError("Conditions must cover the generation range and complete future blocks")
    valid = torch.ones(n, h, device=history_root.device, dtype=torch.bool)
    if stats.local:
        from .local_motion import normalize_explicit
        latent = tokenizer.encode(stats.pose.normalize(history_body), valid, standardized=True)
        explicit = normalize_explicit(future_values, stats)
    else:
        latent = tokenizer.encode(stats.body.normalize(history_body), valid, standardized=True)
        explicit = stats.explicit(future_values[..., :5], future_values[..., 5:])
    values = torch.where(future_known, explicit, torch.zeros_like(explicit))
    if text is None:
        text = history_root.new_zeros(n, 1, tokenizer.config.text_dim)
    request = Request(
        stats.root.normalize(history_root), latent, valid, values, future_known,
        torch.ones(n, generation_frames, device=valid.device, dtype=torch.bool), erp,
        text, valid[:, :1], history_root[:, 0, 3:5])
    return request


@torch.no_grad()
def continue_request(request, predicted_root, predicted_latent, stats, executed_frames,
                     history_frames, future_values, future_known, generation_frames, erp,
                     *, tokenizer):
    """Retain executed latent blocks, recenter Root and set the next conditions.

    All batch members use complete, unpadded histories. Counts are multiples
    of four. `future_values` uses the OLD centered Z-up frame but the NEW
    generation start time. `erp` must be the observation at the NEW history end;
    pass an all-zero image explicitly when no observation is available.

    Returns (next_request, horizontal_origin_shift). Accumulate the shift to
    recover external positions. Unexecuted predictions are discarded.
    """
    if stats.local:
        raise ValueError("joint_local_v2 replans with measured q/Root history via make_local_request")
    if (executed_frames < 4 or executed_frames > predicted_root.shape[1] or
            history_frames < 4 or generation_frames < 4 or
            any(n % 4 for n in (executed_frames, history_frames, generation_frames))):
        raise ValueError("Execution/history/generation must contain complete four-frame blocks")
    if future_values.shape[1] < generation_frames or future_values.shape[1] % 4:
        raise ValueError("Conditions must cover generation and complete future blocks")
    root = stats.root.denormalize(torch.cat((request.history_root, predicted_root[:, :executed_frames]), 1))
    executed_latent = tokenizer.requantize(predicted_latent[:, :executed_frames//4],
                                           standardized=True)
    latent = torch.cat((request.history_latent, executed_latent), 1)
    root, latent = root[:, -history_frames:], latent[:, -history_frames//4:]
    shift = root[:, -1, :3] * root.new_tensor((1, 1, 0))
    root = root.clone()
    root[..., :3] -= shift[:, None]
    explicit = future_values.clone()
    explicit[..., :3] -= shift[:, None]
    values = stats.explicit(explicit[..., :5], explicit[..., 5:])
    values = torch.where(future_known, values, torch.zeros_like(values))
    n, h = root.shape[:2]
    valid = torch.ones(n, h, dtype=torch.bool, device=root.device)
    next_request = Request(stats.root.normalize(root), latent, valid, values, future_known,
                           torch.ones(n, generation_frames, dtype=torch.bool, device=root.device),
                           erp, request.text, request.text_valid, root[:, 0, 3:5])
    return next_request, shift


def robot_output(root, motion, skeleton, origin=None, yaw=None):
    """Export the same direct q and FK used by training, without projection."""
    position = motion.position
    rotation = motion.rotation
    if origin is not None:
        position = position+origin[:, None, None]
    if yaw is not None:
        position = torch.einsum("btnc,bcd->btnd", position, yaw)
        rotation = yaw[:, None, None].transpose(-1, -2) @ rotation
    position, rotation = skeleton.to_robot(position, rotation)
    lower, upper = skeleton.limits.unbind(-1)
    return dict(joint_pos=motion.joint_pos, root_position=position[..., 0, :],
                root_rotation=rotation[..., 0, :, :],
                link_position=position, link_rotation=rotation,
                joint_finite=torch.isfinite(motion.joint_pos),
                joint_limit_violation=(motion.joint_pos < lower) | (motion.joint_pos > upper),
                network_root=root, network_body=motion.body)
