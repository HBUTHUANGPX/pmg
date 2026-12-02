from types import SimpleNamespace

import torch

from md_pmg.evaluation import _metrics, _select_windows
from md_pmg.features import CONTACT, ROTATION, VELOCITY, matrix_to_6d


def _body(frames, batch=1):
    body = torch.zeros(batch, frames, 385)
    rotation = torch.eye(3).expand(batch, frames, 32, 3, 3)
    body[..., ROTATION] = matrix_to_6d(rotation).reshape(batch, frames, 32*6)
    return body


def _root(frames, batch=1):
    root = torch.zeros(batch, frames, 5)
    root[..., 1] = .7
    root[..., 3] = 1.
    return root


def test_contact_and_velocity_corruptions_only_change_their_metrics(skeleton):
    frames = 8
    root = _root(frames)
    target = _body(frames)
    target[..., CONTACT] = 1.
    target[..., VELOCITY] = .25
    q = torch.zeros(1, frames, 27)
    baseline = _metrics(root, target.clone(), root, target, q, skeleton, 25, predicted_q=q)

    contacts = target.clone()
    contacts[..., CONTACT] = 0.
    contact_metrics = _metrics(root, contacts, root, target, q, skeleton, 25, predicted_q=q)
    assert contact_metrics["contact_f1"] == 0
    assert contact_metrics["contact_recall"] == 0
    torch.testing.assert_close(contact_metrics["velocity_head_gt_rmse_m_s"],
                               baseline["velocity_head_gt_rmse_m_s"])

    velocity = target.clone()
    velocity[..., VELOCITY] = 0.
    velocity_metrics = _metrics(root, velocity, root, target, q, skeleton, 25, predicted_q=q)
    assert velocity_metrics["velocity_head_gt_rmse_m_s"] > 0
    assert velocity_metrics["velocity_head_gt_rmse_m_s"] != (
        baseline["velocity_head_gt_rmse_m_s"])
    torch.testing.assert_close(velocity_metrics["contact_f1"], baseline["contact_f1"])


def test_constant_reference_has_zero_derivatives_and_seam(skeleton):
    root = _root(12)
    body = _body(12)
    q = torch.zeros(1, 12, 27)
    metrics = _metrics(root, body, root, body, q, skeleton, 25,
                       history_root=root[:, :1], predicted_q=q)
    assert metrics["reference_speed_rms_m_s"] == 0
    assert metrics["reference_accel_rms_m_s2"] == 0
    assert metrics["reference_root_angular_velocity_rms_rad_s"] == 0
    assert metrics["reference_root_angular_acceleration_rms_rad_s2"] == 0
    assert metrics["root_reference_seam_position_m"] == 0
    assert metrics["root_reference_seam_heading_rad"] == 0
    assert metrics["root_seam_position_error_m"] == 0
    assert metrics["root_seam_heading_error_rad"] == 0


def test_heading_change_does_not_count_as_meters_at_seam(skeleton):
    root, body = _root(12), _body(12)
    predicted = root.clone()
    predicted[..., 3], predicted[..., 4] = 0., 1.
    metrics = _metrics(predicted, body, root, body, torch.zeros(1, 12, 27),
                       skeleton, 25, history_root=root[:, :2], predicted_q=torch.zeros(1, 12, 27))
    assert metrics["root_seam_position_m"] == 0
    torch.testing.assert_close(metrics["root_seam_heading_rad"], torch.tensor(torch.pi/2))


def test_penetration_queries_joint_fk_only_once(skeleton):
    calls = []

    class Scene:
        def distance(self, points, scene_id):
            calls.append((points.shape, scene_id))
            return torch.full(points.shape[:-1], -.02, device=points.device)

    root, body = _root(8), _body(8)
    metrics = _metrics(root, body, root, body, torch.zeros(1, 8, 27), skeleton, 25,
                       scene_geometry=Scene(), scene_id=torch.zeros(1, dtype=torch.long),
                       origin=torch.zeros(1, 3), yaw=torch.eye(3)[None],
                       predicted_q=torch.zeros(1, 8, 27))
    assert len(calls) == 1
    torch.testing.assert_close(metrics["penetration_mean_m"],
                               torch.tensor(.02))


def test_stratified_selection_covers_flat_and_stair_clips():
    lengths = torch.full((4,), 80)
    offsets = lengths.cumsum(0)-lengths
    heights = torch.zeros(4*80, 4)
    heights[2*80+20:, :] = torch.arange(4)[None]*.05
    corpus = SimpleNamespace(
        lengths=lengths, offsets=offsets,
        storage={"support_height": heights},
        records=[dict(id=f"clip-{i}", source=f"/source/{i}.npz") for i in range(4)])
    windows, _ = _select_windows(corpus, 4, 60, 8, seed=7)
    assert len(windows) == 4
    assert {window["clip_index"] for window in windows} == {0, 1, 2, 3}
    assert {window["terrain"] for window in windows} == {"flat", "stair"}
    assert len({window["start"] for window in windows}) > 1
    assert all(0 <= window["start"] < window["available_starts"] for window in windows)
