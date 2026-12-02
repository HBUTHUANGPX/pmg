import math

import pytest
import torch

from md_pmg.erp_camera import CameraMount


PIVOT = torch.tensor((-0.00022158, -0.0185, 0.293), dtype=torch.float64)
LF_OFFSET = torch.tensor((0.06249, 0.08099, 0.05922), dtype=torch.float64)
LF_WAIST_29 = torch.tensor(
    (0.08314383121012892, 0.06249, 0.3144992258876014), dtype=torch.float64
)


def ry(degrees):
    angle = torch.deg2rad(torch.tensor(degrees, dtype=torch.float64))
    cosine, sine = angle.cos(), angle.sin()
    return torch.stack(
        (
            torch.stack((cosine, torch.zeros_like(cosine), sine)),
            torch.tensor((0., 1., 0.), dtype=torch.float64),
            torch.stack((-sine, torch.zeros_like(sine), cosine)),
        )
    )


def test_exact_29_degree_center():
    mount = CameraMount().double()
    position, rotation = mount(torch.zeros(3, dtype=torch.float64), torch.eye(3, dtype=torch.float64))

    torch.testing.assert_close(position, LF_WAIST_29, atol=1e-12, rtol=0)
    torch.testing.assert_close(rotation, ry(29.), atol=1e-12, rtol=0)


def test_zero_pitch_matches_original_lf_offset():
    mount = CameraMount(pitch_down_deg=0.).double()
    position, rotation = mount(torch.zeros(3, dtype=torch.float64), torch.eye(3, dtype=torch.float64))

    torch.testing.assert_close(position, PIVOT + LF_OFFSET, atol=1e-12, rtol=0)
    torch.testing.assert_close(rotation, torch.eye(3, dtype=torch.float64), atol=1e-12, rtol=0)


def test_rotated_waist_yaw_is_equivariant():
    mount = CameraMount().double()
    yaw = torch.tensor(
        ((0., -1., 0.), (1., 0., 0.), (0., 0., 1.)), dtype=torch.float64
    )
    translation = torch.tensor((1.25, -0.5, 0.75), dtype=torch.float64)
    position, rotation = mount(translation, yaw)

    torch.testing.assert_close(position, translation + yaw @ LF_WAIST_29, atol=1e-12, rtol=0)
    torch.testing.assert_close(rotation, yaw @ ry(29.), atol=1e-12, rtol=0)


@pytest.mark.parametrize("dtype", (torch.float32, torch.float64))
def test_batch_shape_dtype_and_device(dtype):
    mount = CameraMount().to(dtype=dtype)
    position = torch.zeros(2, 5, 3, dtype=dtype)
    rotation = torch.eye(3, dtype=dtype).expand(2, 5, 3, 3)

    camera_position, camera_rotation = mount(position, rotation)

    assert camera_position.shape == (2, 5, 3)
    assert camera_rotation.shape == (2, 5, 3, 3)
    assert camera_position.dtype == dtype
    assert camera_rotation.dtype == dtype
    assert camera_position.device == position.device
    assert camera_rotation.device == rotation.device


def test_intrinsic_down20_ray_has_49_degree_world_pitch():
    mount = CameraMount().double()
    _, rotation = mount(torch.zeros(3, dtype=torch.float64), torch.eye(3, dtype=torch.float64))
    intrinsic_ray = torch.tensor(
        (math.cos(math.radians(20.)), 0., -math.sin(math.radians(20.))),
        dtype=torch.float64,
    )
    world_ray = rotation @ intrinsic_ray
    expected = torch.tensor(
        (math.cos(math.radians(49.)), 0., -math.sin(math.radians(49.))),
        dtype=torch.float64,
    )

    torch.testing.assert_close(world_ray, expected, atol=1e-12, rtol=0)
    assert mount.metadata()["optical_axis_total_pitch_down_deg"] == 49.


def test_metadata_documents_mount_contract():
    metadata = CameraMount().metadata()

    expected = {
        "head_pitch_down_deg": 29.,
        "optical_axis_pitch_down_deg": 20.,
        "optical_axis_total_pitch_down_deg": 49.,
        "neck_pitch_pivot_waist": [-0.00022158, -0.0185, 0.293],
        "lf_waist": [0.08314383121012892, 0.06249, 0.3144992258876014],
        "rf_baseline": [0., -0.12498, 0.],
        "camera_rotation_frame": "neck_to_world",
    }
    assert metadata['lf_waist'] == pytest.approx(expected.pop('lf_waist'), abs=1e-12)
    assert {key: value for key, value in metadata.items() if key != 'lf_waist'} == expected
    assert CameraMount(0.).metadata()['lf_waist'] == pytest.approx([.06226842, .06249, .35222], abs=1e-12)
