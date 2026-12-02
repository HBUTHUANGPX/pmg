import torch
import pytest

from md_pmg.body_observation import BodyObservation
from md_pmg.local_motion import canonicalize, heading_matrix


def test_cached_camera_and_sensor_identity_match_rescans(skeleton, monkeypatch):
    from md_pmg import body_observation
    monkeypatch.setattr(body_observation, "robot_visuals", lambda *_: ([], []))
    scene = dict(triangles=torch.empty(0, 3, 3),
                 triangle_owners=torch.empty(0, dtype=torch.long), floor=0.)
    observer = BodyObservation([scene], skeleton, skeleton.urdf, "cpu")
    view = observer.mount.metadata()
    contract = dict(view=view, calibration_identity=observer.sensor_identity)
    observer.validate_cache(contract, view)
    changed = {**contract, "calibration_identity": {**observer.sensor_identity, "erp_geometry": "different"}}
    with pytest.raises(ValueError, match="calibration"):
        observer.validate_cache(changed, view)
    with pytest.raises(ValueError, match="mount"):
        observer.validate_cache(contract, {**view, "head_pitch_down_deg": 0})


def test_rescan_is_invariant_to_window_origin_and_heading(skeleton, monkeypatch):
    from md_pmg import body_observation
    monkeypatch.setattr(body_observation, "robot_visuals", lambda *_: ([], []))
    scene = dict(triangles=torch.empty(0, 3, 3),
                 triangle_owners=torch.empty(0, dtype=torch.long), floor=0.)
    observer = BodyObservation([scene], skeleton, skeleton.urdf, "cpu")
    q = torch.zeros(2, 8, 27)
    q[..., 0] = .3
    q[..., 2] = .2
    root = torch.zeros(2, 8, 3)
    root[..., 0] = torch.arange(8)*.02+3.
    root[..., 1] = -2.
    root[..., 2] = .7
    pitch = torch.tensor([[.98, 0., .2], [0., 1., 0.], [-.2, 0., .98]])
    turn = heading_matrix(torch.tensor([.7, -1.2]))[:, None] @ pitch
    p, r = skeleton(q, root, turn.expand(2, 8, 3, 3))
    sample = dict(q=q, position=p, rotation=r, support_height=torch.zeros(2, 8, 4),
                  scene_id=torch.zeros(2, dtype=torch.long))
    cached = torch.full((2, 2, 40, 40), .123)
    time = torch.tensor([5., 4.5])
    identity = dict(origin=torch.zeros(2, 3), yaw=torch.eye(3).expand(2, 3, 3),
                    scene_id=sample["scene_id"])
    expected = observer.rescan(sample, identity, time, cached, history=4, augment=False)
    local = canonicalize(sample)
    actual = observer.rescan(local, local, time, cached, history=4, augment=False)
    torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-5)
    # The interpolation between the final real frame and the first generated
    # frame must not reuse the original (truth) depth capture.
    fraction = observer.rescan(local, local, torch.full((2,), 3.5), cached,
                               history=4, augment=False)
    assert not torch.equal(fraction, cached)
