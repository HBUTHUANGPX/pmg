"""Joint decoder contract and one shared differentiable physical FK."""

from dataclasses import dataclass

import torch

from .features import ROTATION, VELOCITY, matrix_to_6d, rotation_6d_to_matrix, horizontal_position


DECODED_DIM = 137
JOINT = slice(4, 31)
ROOT_ROTATION = slice(31, 37)
MOTION_CHANNELS = slice(37, 137)  # 96 link velocities and four contact scores


@dataclass
class JointMotion:
    joint_pos: torch.Tensor
    position: torch.Tensor
    rotation: torch.Tensor
    body: torch.Tensor


def joint_target(condition, body, joint_pos, stats):
    """Normalized [condition4, q27, root6D6, velocity96, contact4]."""
    normalized = stats.body.normalize(body)
    return torch.cat((condition, stats.joint.normalize(joint_pos),
                      normalized[..., ROTATION.start:ROTATION.start+6],
                      normalized[..., VELOCITY.start:]), -1)


def decode_joints(decoded, root, stats, skeleton):
    """Root position and Root orientation use network Z-up; local axes use URDF.

    The FK root matrix maps URDF local vectors into the network frame. Thus no
    second basis conversion of local axes/offsets is needed. Do not clamp q:
    supervision, exported q and all physical losses must use the same motion.
    """
    with torch.autocast(device_type=decoded.device.type, enabled=False):
        decoded, root = decoded.float(), root.float()
        if stats.local:
            from .local_motion import heading_matrix, remove_heading
            pose = stats.pose.denormalize(decoded[..., :33])
            q = pose[..., :27]
            angle = torch.atan2(root[..., 4], root[..., 3])
            rotation = heading_matrix(angle) @ remove_heading(rotation_6d_to_matrix(pose[..., 27:33]))
            position, rotations = skeleton(q, root[..., :3], rotation)
            # Legacy physical container for diagnostics only. No velocity head.
            contact = decoded[..., 33:37]
            if stats.contact_head == "logit_bce":
                contact = contact.sigmoid()
            channels = torch.cat((decoded.new_zeros(*decoded.shape[:2], 96), contact), -1)
            body = torch.cat(((position[..., 1:, :]-horizontal_position(root[..., :3])[..., None, :]).flatten(-2),
                              matrix_to_6d(rotations).flatten(-2), channels), -1)
            return JointMotion(q, position, rotations, body)
        q = stats.joint.denormalize(decoded[..., JOINT])
        section = slice(ROTATION.start, ROTATION.start+6)
        root6d = (decoded[..., ROOT_ROTATION] * (stats.body.variance[section]+1e-5).sqrt()
                  + stats.body.mean[section])
        channels = (decoded[..., MOTION_CHANNELS] *
                    (stats.body.variance[VELOCITY.start:]+1e-5).sqrt()
                    + stats.body.mean[VELOCITY.start:])
        rotation = rotation_6d_to_matrix(root6d)
        position, rotations = skeleton(q, root[..., :3], rotation)
        horizontal = horizontal_position(root[..., :3])
        body = torch.cat(((position[..., 1:, :]-horizontal[..., None, :]).flatten(-2),
                          matrix_to_6d(rotations).flatten(-2), channels), -1)
    return JointMotion(q, position, rotations, body)
