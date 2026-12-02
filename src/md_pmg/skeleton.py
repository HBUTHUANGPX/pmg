"""Fixed RXP2 topology. Python traverses depths, never samples or frames."""

from pathlib import Path
import math
import xml.etree.ElementTree as ET

import torch
from torch import nn

from .features import quaternion_to_matrix

JOINT_NAMES = [name + "_joint" for name in (
    "waist_yaw", "waist_roll", "waist_pitch",
    "r_shoulder_pitch", "r_shoulder_roll", "r_shoulder_yaw", "r_elbow", "r_wrist_roll", "r_wrist_pitch",
    "l_shoulder_pitch", "l_shoulder_roll", "l_shoulder_yaw", "l_elbow", "l_wrist_roll", "l_wrist_pitch",
    "r_hip_pitch", "r_hip_roll", "r_hip_yaw", "r_knee", "r_ankle_pitch", "r_ankle_roll",
    "l_hip_pitch", "l_hip_roll", "l_hip_yaw", "l_knee", "l_ankle_pitch", "l_ankle_roll",
)]


class Skeleton(nn.Module):
    def __init__(self, urdf):
        super().__init__()
        self.urdf = str(Path(urdf).resolve())
        tree = ET.parse(urdf).getroot()
        joints = {j.attrib["name"]: j for j in tree.findall("joint")}
        self.link_names = ["base_link"] + [joints[n].find("child").attrib["link"] for n in JOINT_NAMES]
        parents, offsets, axes, limits = [-1], [[0., 0., 0.]], [], []
        for name in JOINT_NAMES:
            j = joints[name]
            origin = j.find("origin")
            if any(float(v) != 0 for v in origin.attrib.get("rpy", "0 0 0").split()):
                raise ValueError("This RXP2 adapter requires zero joint-origin RPY")
            parents.append(self.link_names.index(j.find("parent").attrib["link"]))
            offsets.append([float(v) for v in origin.attrib["xyz"].split()])
            axes.append([float(v) for v in j.find("axis").attrib["xyz"].split()])
            limits.append([float(j.find("limit").attrib[k]) for k in ("lower", "upper")])
        parents += [27, 27, 21, 21]
        offsets += [[-.03855, 0., -.047000244], [.09275, 0., -.047000244]] * 2
        self.link_names += ["left_heel", "left_toe", "right_heel", "right_toe"]
        self.register_buffer("parent", torch.tensor(parents, dtype=torch.long))
        self.register_buffer("offsets", torch.tensor(offsets))
        self.register_buffer("axes", torch.tensor(axes))
        self.register_buffer("limits", torch.tensor(limits))
        self.register_buffer("physical_parent", torch.tensor(parents[1:28]), persistent=False)
        self.register_buffer("physical_child", torch.arange(1, 28), persistent=False)
        self.register_buffer("marker_parent", torch.tensor(parents[28:]), persistent=False)
        self.register_buffer("identity", torch.eye(3), persistent=False)
        x, y, z = self.axes.unbind(-1)
        zero = torch.zeros_like(x)
        skew = torch.stack((zero, -z, y, z, zero, -x, -y, x, zero), -1).reshape(27, 3, 3)
        self.register_buffer("skew", skew, persistent=False)
        self.register_buffer("skew2", skew @ skew, persistent=False)
        depths = [0]
        for p in parents[1:]:
            depths.append(depths[p] + 1)
        levels = [[i for i, d in enumerate(depths) if d == depth] for depth in range(max(depths) + 1)]
        self.depth = len(levels) - 1
        for d in range(1, len(levels)):
            lookup = {node: i for i, node in enumerate(levels[d - 1])}
            self.register_buffer(f"nodes_{d}", torch.tensor(levels[d]), persistent=False)
            self.register_buffer(f"gather_{d}", torch.tensor([lookup[parents[i]] for i in levels[d]]),
                                 persistent=False)
            self.register_buffer(f"world_parent_{d}", torch.tensor([parents[i] for i in levels[d]]),
                                 persistent=False)
        order = torch.tensor([node for level in levels for node in level])
        self.register_buffer("restore", order.argsort(), persistent=False)

    def forward(self, q, position, rotation):
        """Physical hinge FK; all inputs in external Z-up or one common basis."""
        angle = q[..., None, None]
        local = self.identity + angle.sin() * self.skew + (1 - angle.cos()) * self.skew2
        markers = self.identity.expand(*q.shape[:-1], 4, 3, 3)
        local = torch.cat((self.identity.expand(*q.shape[:-1], 1, 3, 3), local, markers), -3)
        ps, rs = [position.unsqueeze(-2)], [rotation.unsqueeze(-3)]
        for d in range(1, self.depth + 1):
            nodes, gather = getattr(self, f"nodes_{d}"), getattr(self, f"gather_{d}")
            parent_r = rs[-1].index_select(-3, gather)
            ps.append(ps[-1].index_select(-2, gather) +
                      (parent_r @ self.offsets.index_select(0, nodes)[..., None]).squeeze(-1))
            rs.append(parent_r @ local.index_select(-3, nodes))
        return (torch.cat(ps, -2).index_select(-2, self.restore),
                torch.cat(rs, -3).index_select(-3, self.restore))

    def free_positions(self, position, world_rotation):
        """ARDY free-joint FK: offsets rotated by the predicted parent world R."""
        ps = [position.unsqueeze(-2)]
        for d in range(1, self.depth + 1):
            nodes = getattr(self, f"nodes_{d}")
            parent = getattr(self, f"world_parent_{d}")
            gather = getattr(self, f"gather_{d}")
            ps.append(ps[-1].index_select(-2, gather) +
                      (world_rotation.index_select(-3, parent) @
                       self.offsets.index_select(0, nodes)[..., None]).squeeze(-1))
        return torch.cat(ps, -2).index_select(-2, self.restore)

    def to_network(self, position, rotation):
        return position, rotation

    def to_robot(self, position, rotation):
        return position, rotation

    def project_joints(self, rotation, previous=None):
        """Closest legal hinge rotation. Batched over frames and joints."""
        parent = rotation.index_select(-3, self.physical_parent)
        child = rotation.index_select(-3, self.physical_child)
        relative = parent.transpose(-1, -2) @ child
        c = relative.diagonal(dim1=-2, dim2=-1).sum(-1) - (
            self.axes * (relative @ self.axes[..., None]).squeeze(-1)).sum(-1)
        skew = torch.stack((relative[..., 2, 1]-relative[..., 1, 2],
                            relative[..., 0, 2]-relative[..., 2, 0],
                            relative[..., 1, 0]-relative[..., 0, 1]), -1)
        s = (skew * self.axes).sum(-1)
        theta = torch.atan2(s, c)
        lower, upper = self.limits.unbind(-1)
        candidates = torch.stack((theta-2*math.pi, theta, theta+2*math.pi,
                                  lower.expand_as(theta), upper.expand_as(theta)), -1)
        legal = (candidates >= lower[..., None]) & (candidates <= upper[..., None])
        score = c[..., None] * candidates.cos() + s[..., None] * candidates.sin()
        score = score.masked_fill(~legal, -torch.inf)
        best = score.amax(-1, keepdim=True)
        reference = torch.zeros_like(theta) if previous is None else previous
        if reference.ndim == theta.ndim-1:
            reference = reference.unsqueeze(-2)
        distance = (candidates-reference[..., None]).abs().masked_fill(score < best-1e-7, torch.inf)
        choice = distance.argmin(-1, keepdim=True)
        q = candidates.gather(-1, choice).squeeze(-1)
        degenerate = c.square() + s.square() < 1e-12
        if q.ndim == 3:
            # A degenerate hinge has no unique angle. Hold the last valid
            # prediction, using the supplied previous angle before frame zero.
            frame = torch.arange(q.shape[1], device=q.device)[None, :, None]
            last = torch.where(~degenerate, frame, -1).cummax(1).values
            held = q.gather(1, last.clamp_min(0))
            q = torch.where(last >= 0, held, reference.clamp(lower, upper))
        else:
            q = torch.where(degenerate, reference.clamp(lower, upper), q)
        return q, degenerate

    def from_raw(self, q, root_position, root_quaternion):
        p, r = self(q, root_position, quaternion_to_matrix(root_quaternion))
        return self.to_network(p, r)
