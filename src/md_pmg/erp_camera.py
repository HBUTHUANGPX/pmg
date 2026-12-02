"""Fixed RXP2 LF ERP camera mount in the waist frame."""

import math

import torch
from torch import nn


class CameraMount(nn.Module):
    """Place the pitched LF camera and expose its neck-to-world rotation.

    Input poses are in the external RXP2 frame: Z up, +X forward, +Y left.
    ERP rays remain in the original head frame, whose optical axis is already
    pitched down by 20 degrees.
    """

    OPTICAL_AXIS_PITCH_DOWN_DEG = 20.
    NECK_PITCH_PIVOT_WAIST = (-0.00022158, -0.0185, 0.293)
    LF_OFFSET_NECK = (0.06249, 0.08099, 0.05922)
    RF_BASELINE_NECK = (0., -0.12498, 0.)

    def __init__(self, pitch_down_deg=29.):
        super().__init__()
        self.pitch_down_deg = float(pitch_down_deg)
        angle = math.radians(self.pitch_down_deg)
        cosine, sine = math.cos(angle), math.sin(angle)
        x, y, z = self.LF_OFFSET_NECK
        px, py, pz = self.NECK_PITCH_PIVOT_WAIST
        self.lf_waist_values = (px+cosine*x+sine*z, py+y, pz-sine*x+cosine*z)

        # Positive pitch about +Y turns +X downward.
        self.register_buffer(
            "pitch_rotation",
            torch.tensor(
                ((cosine, 0., sine), (0., 1., 0.), (-sine, 0., cosine)),
                dtype=torch.float64,
            ),
        )
        self.register_buffer(
            "lf_waist",
            torch.tensor(self.lf_waist_values, dtype=torch.float64),
        )

    def forward(self, waist_position, waist_rotation):
        """Map waist poses to LF camera poses with shapes (..., 3) and (..., 3, 3)."""
        pitch = self.pitch_rotation.to(
            device=waist_position.device, dtype=waist_position.dtype
        )
        lf_offset = self.lf_waist.to(
            device=waist_position.device, dtype=waist_position.dtype
        )
        camera_position = waist_position + waist_rotation @ lf_offset
        camera_rotation = waist_rotation @ pitch
        return camera_position, camera_rotation

    def metadata(self):
        """JSON-compatible description of the fixed mount geometry."""
        return {
            "head_pitch_down_deg": self.pitch_down_deg,
            "optical_axis_pitch_down_deg": self.OPTICAL_AXIS_PITCH_DOWN_DEG,
            "optical_axis_total_pitch_down_deg": (
                self.pitch_down_deg + self.OPTICAL_AXIS_PITCH_DOWN_DEG
            ),
            "neck_pitch_pivot_waist": list(self.NECK_PITCH_PIVOT_WAIST),
            "lf_waist": list(self.lf_waist_values),
            "rf_baseline": list(self.RF_BASELINE_NECK),
            "camera_rotation_frame": "neck_to_world",
        }
