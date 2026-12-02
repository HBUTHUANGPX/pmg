import json

import numpy as np
import pytest
import torch

from md_pmg.data import prepare, sha256
from md_pmg.features import CONTACT, build_features
from md_pmg.skeleton import JOINT_NAMES


CAPTURE_FRAMES = [0, 5, 10, 15, 20, 25, 30, 35, 80, 85, 90, 95, 100, 105, 110, 115]


def test_erp_capture_timing_from_actual_prepare(tmp_path, skeleton):
    raw_dir = tmp_path / "data" / "raw"
    raw_dir.mkdir(parents=True)
    raw_path = raw_dir / "flat.npz"
    frames = 120
    body_positions = np.zeros((frames, 1, 3), dtype=np.float32)
    body_positions[..., 2] = 0.75
    body_quaternions = np.zeros((frames, 1, 4), dtype=np.float32)
    body_quaternions[..., 0] = 1.0
    np.savez(
        raw_path,
        fps=np.array(50.0, dtype=np.float32),
        joint_names=np.array(JOINT_NAMES),
        body_names=np.array(["base_link"]),
        joint_pos=np.zeros((frames, len(JOINT_NAMES)), dtype=np.float32),
        body_pos_w=body_positions,
        body_quat_w=body_quaternions,
        contact_intent_pairs=np.array(["environment:floor"]),
    )

    erp_root = tmp_path / "erp"
    erp_root.mkdir()
    capture_ids = torch.arange(len(CAPTURE_FRAMES), dtype=torch.float32)
    torch.save(
        {
            "frame": torch.tensor(CAPTURE_FRAMES, dtype=torch.long),
            "depth": capture_ids[:, None, None].expand(-1, 40, 40).clone(),
            "valid": torch.ones(len(CAPTURE_FRAMES), 40, 40, dtype=torch.bool),
        },
        erp_root / "flat.pt",
    )
    erp_manifest = {
        "contract": {
            "depth_metric": "optical_z_m",
            "urdf_sha256": sha256(skeleton.urdf),
            "floor_z": 0.0,
        },
        "records": [{
            "id": "flat",
            "cache": "flat.pt",
            "source_identity": {
                "source_sha256": sha256(raw_path),
                "scene": {"flat": True},
            },
        }],
    }
    (erp_root / "manifest.json").write_text(json.dumps(erp_manifest))
    motion_manifest = tmp_path / "motion.json"
    motion_manifest.write_text(json.dumps({
        "train": [{"id": "flat", "path": str(raw_path)}],
        "validation": [],
    }))

    result = prepare({
        "output": tmp_path / "prepared",
        "motion_manifest": motion_manifest,
        "erp_cache": erp_root,
        "urdf": skeleton.urdf,
        "device": "cpu",
    })
    payload = torch.load(tmp_path / "prepared" / "flat.pt", weights_only=False)
    index = payload["observation_index"]
    assert index.shape == (60, 3)
    assert result["schema"] == "md_pmg.positions.v3"

    # Columns are the requested 60, 80 and 100 ms delays.
    hand_computed = {
        0: (-1, -1, -1),
        2: (0, 0, -1),
        3: (0, 0, 0),
        4: (1, 0, 0),
        5: (1, 1, 1),
        7: (2, 2, 1),
        9: (3, 2, 2),
        10: (3, 3, 3),
        28: (-1, -1, -1),
        42: (8, 8, -1),
    }
    for frame, expected in hand_computed.items():
        assert tuple(index[frame].tolist()) == expected

    # Use original 50Hz ticks, including exact arrival-time equality.
    capture_time = torch.tensor(CAPTURE_FRAMES)
    delays = torch.tensor([3, 4, 5])
    frame_time = 2*torch.arange(index.shape[0])
    arrival = frame_time[:, None] - delays
    for frame in range(index.shape[0]):
        for column in range(3):
            selected = int(index[frame, column])
            if selected >= 0:
                selected_time = capture_time[selected]
                assert selected_time <= arrival[frame, column]
                # No later valid capture was available at arrival.
                assert not ((capture_time > selected_time) &
                            (capture_time <= arrival[frame, column])).any()
            else:
                available = capture_time <= arrival[frame, column]
                assert not available.any() or (
                    frame_time[frame] - capture_time[available].max() > 15
                )


def test_contact_marker_identity_and_offsets(skeleton):
    assert skeleton.link_names[28:] == ["left_heel", "left_toe", "right_heel", "right_toe"]
    torch.testing.assert_close(
        skeleton.parent[28:], torch.tensor([27, 27, 21, 21])
    )
    expected = torch.tensor([
        [-0.03855, 0.0, -0.047000244],
        [0.09275, 0.0, -0.047000244],
        [-0.03855, 0.0, -0.047000244],
        [0.09275, 0.0, -0.047000244],
    ])
    torch.testing.assert_close(skeleton.offsets[28:], expected, atol=0.0, rtol=0.0)


def _contact_sample(marker, height, x0, x1):
    position = torch.zeros(1, 2, 32, 3)
    position[..., 28 + marker, 2] = height
    position[:, 0, 28:, 0] = x0
    position[:, 1, 28:, 0] = x1
    rotation = torch.eye(3).expand(1, 2, 32, 3, 3)
    support = torch.zeros(1, 2, 4)
    support_id = torch.zeros(1, 2, 4, dtype=torch.long)
    return build_features(position, rotation, support, support_id)


@pytest.mark.parametrize("marker", range(4))
@pytest.mark.parametrize(
    ("height", "expected"),
    [
        (float(np.nextafter(np.float32(0.03), np.float32(-np.inf))), True),
        (float(np.float32(0.03)), False),
        (float(np.nextafter(np.float32(0.03), np.float32(np.inf))), False),
    ],
)
def test_contact_distance_is_strictly_below_3cm(marker, height, expected):
    _, body = _contact_sample(marker, height, 0.0, 0.0)
    assert bool(body[0, 0, CONTACT][marker]) is expected


@pytest.mark.parametrize("marker", range(4))
@pytest.mark.parametrize(
    ("endpoint", "expected"),
    [
        (float(np.nextafter(np.float32(0.0053645344), np.float32(-np.inf))), True),
        (float(np.float32(0.0053645344)), False),
        (float(np.nextafter(np.float32(0.0053645344), np.float32(np.inf))), False),
    ],
)
def test_contact_speed_is_strictly_below_5cm_s(marker, endpoint, expected):
    x0 = float(np.float32(0.0033645344))
    position = torch.zeros(1, 2)
    position[0, 0], position[0, 1] = x0, endpoint
    speed = (position[0, 1] - position[0, 0]) * 25
    assert speed.ndim == 0 and torch.isfinite(speed)
    if endpoint == float(np.float32(0.0053645344)):
        assert speed == torch.tensor(0.05)
    _, body = _contact_sample(marker, 0.0, x0, endpoint)
    assert bool(body[0, 0, CONTACT][marker] > 0.5) is expected


def test_official_reference_checkout(official_checkout):
    assert (official_checkout / "ardy/model/diffusion.py").is_file()
    assert (official_checkout / "ardy/model/autoencoder/transformer.py").is_file()
