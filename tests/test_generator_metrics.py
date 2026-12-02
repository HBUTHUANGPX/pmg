from dataclasses import replace
import math
from types import SimpleNamespace

import torch

from md_pmg.evaluation import _metrics
from md_pmg.features import (MotionStatistics, POSITION, ROTATION, build_features,
                             matrix_to_6d)
from md_pmg.joint_motion import decode_joints, joint_target
from md_pmg.metrics import (GENERATOR_NAMES, MOTION_NAMES, HEADING_DYNAMICS_NAMES,
                            generator_metrics, heading_dynamics_metrics)


def _generator_fixture(skeleton, frames=4, batch=1, history=3):
    q = torch.zeros(batch, frames, 27)
    position, rotation = skeleton.from_raw(
        q, torch.zeros(batch, frames, 3),
        torch.tensor((1., 0., 0., 0.)).expand(batch, frames, 4))
    support = torch.zeros(batch, frames, 4, dtype=torch.long)
    root, body = build_features(position, rotation, position[..., 28:, 2], support)
    stats = MotionStatistics()
    decoded = joint_target(torch.zeros(batch, frames, 4), body, q, stats)
    return decode_joints(decoded, root, stats, skeleton), root, body, q, stats, support


def _batch(body, root, q, support, history_q):
    return dict(body=body, root=root, q=q, support_id=support,
                history_q=history_q)


def _request(valid, root, stats):
    return SimpleNamespace(generation_valid=valid,
                           history_root=stats.root.normalize(root[:, :2]))


def _evaluation_body(frames, batch=1):
    body = torch.zeros(batch, frames, 385)
    rotation = torch.eye(3).expand(batch, frames, 32, 3, 3)
    body[..., ROTATION] = matrix_to_6d(rotation).reshape(batch, frames, 32*6)
    return body


def _evaluation_root(frames, batch=1):
    root = torch.zeros(batch, frames, 5)
    root[..., 1] = .7
    root[..., 3] = 1.
    return root


def test_generator_names_and_perfect_diagnostics(skeleton):
    motion, root, body, q, stats, support = _generator_fixture(skeleton)
    request = _request(torch.ones(1, 4, dtype=torch.bool), root, stats)
    batch = _batch(body, root, q, support, torch.zeros(1, 3, 27))
    names = GENERATOR_NAMES
    assert names[:len(MOTION_NAMES)] == MOTION_NAMES
    assert names[len(MOTION_NAMES):len(MOTION_NAMES)+4] == (
        "train/geometry/actual_heading_mae_deg",
        "train/dynamics/joint_seam_velocity_mae_deg_s",
        "train/dynamics/joint_seam_predicted_speed_deg_s",
        "train/dynamics/joint_seam_reference_speed_deg_s",
    )
    assert names[-6:] == tuple(f"train/dynamics/{name}" for name in HEADING_DYNAMICS_NAMES)

    values = generator_metrics(motion, batch, request, stats, skeleton, 25)
    result = dict(zip(names, values))
    assert values.shape == (len(names),)
    assert not values.requires_grad
    for name in names[len(MOTION_NAMES):]:
        torch.testing.assert_close(result[name], torch.tensor(0.))


def test_generator_seam_units_validity_and_detached(skeleton):
    motion, root, body, q, stats, support = _generator_fixture(
        skeleton, frames=2, batch=2)
    q = torch.full_like(q, .01)
    predicted_q = torch.full_like(q, .02)
    predicted_q[0, 0] = 100.
    predicted_q.requires_grad_()
    motion = replace(motion, joint_pos=predicted_q)
    valid = torch.tensor([[False, True], [True, False]])
    request = _request(valid, root, stats)
    batch = _batch(body, root, q, support, torch.zeros(2, 3, 27))

    rng = torch.random.get_rng_state().clone()
    result = dict(zip(GENERATOR_NAMES, generator_metrics(
        motion, batch, request, stats, skeleton, 25)))
    scale = 25*180/math.pi
    torch.testing.assert_close(
        result["train/dynamics/joint_seam_velocity_mae_deg_s"],
        torch.tensor(.01*scale))
    torch.testing.assert_close(
        result["train/dynamics/joint_seam_predicted_speed_deg_s"],
        torch.tensor(.02*scale))
    torch.testing.assert_close(
        result["train/dynamics/joint_seam_reference_speed_deg_s"],
        torch.tensor(.01*scale))
    assert torch.equal(rng, torch.random.get_rng_state())
    assert not any(value.requires_grad for value in result.values())


def test_actual_heading_catches_robot_with_correct_branch(skeleton):
    motion, root, body, q, stats, support = _generator_fixture(skeleton)
    position = motion.position.clone()
    position[..., 16, :] = 0.
    position[..., 16, 0] = 1.
    position[..., 22, :] = 0.
    motion = replace(motion, position=position)
    root = root.clone()
    root[..., 3] = 1.
    root[..., 4] = 0.
    request = _request(torch.ones(1, 4, dtype=torch.bool), root, stats)
    batch = _batch(body, root, q, support, torch.zeros(1, 3, 27))

    result = dict(zip(GENERATOR_NAMES, generator_metrics(
        motion, batch, request, stats, skeleton, 25)))
    torch.testing.assert_close(
        result["train/geometry/actual_heading_mae_deg"],
        torch.tensor(90.))

    body = _evaluation_body(4)
    body[..., POSITION.start+45] = 1.
    metrics = _metrics(
        root, body, root, _evaluation_body(4), q, skeleton, 25, predicted_q=q)
    torch.testing.assert_close(metrics["actual_heading_mae_deg"], torch.tensor(90.))
    torch.testing.assert_close(
        metrics["actual_vs_branch_heading_mae_deg"], torch.tensor(90.))


def test_actual_heading_wraps_pi(skeleton):
    motion, root, body, q, stats, support = _generator_fixture(skeleton)
    position = motion.position.clone()
    position[..., 16, :] = 0.
    position[..., 22, :] = 0.
    position[..., 22, 1] = -1.
    motion = replace(motion, position=position)
    root = root.clone()
    root[..., 3] = -1.
    root[..., 4] = -torch.zeros(())
    request = _request(torch.ones(1, 4, dtype=torch.bool), root, stats)
    batch = _batch(body, root, q, support, torch.zeros(1, 3, 27))

    result = dict(zip(GENERATOR_NAMES, generator_metrics(
        motion, batch, request, stats, skeleton, 25)))
    torch.testing.assert_close(
        result["train/geometry/actual_heading_mae_deg"], torch.tensor(0.),
        atol=2e-5, rtol=0)

    pred_body = _evaluation_body(4)
    pred_body[..., POSITION.start+64] = -1.
    target_root = _evaluation_root(4)
    target_root[..., 3] = -1.
    target_root[..., 4] = -torch.zeros(())
    metrics = _metrics(
        target_root, pred_body, target_root, _evaluation_body(4), q, skeleton, 25,
        predicted_q=q)
    torch.testing.assert_close(metrics["actual_heading_mae_deg"], torch.tensor(0.),
                               atol=2e-5, rtol=0)


def test_evaluation_joint_seam_units(skeleton):
    root, body = _evaluation_root(4), _evaluation_body(4)
    target_q = torch.full((1, 4, 27), .01)
    predicted_q = torch.full_like(target_q, .02)
    metrics = _metrics(
        root, body, root, body, target_q, skeleton, 25,
        predicted_q=predicted_q, history_q=torch.zeros(1, 27))
    scale = 25*180/math.pi
    torch.testing.assert_close(metrics["joint_seam_velocity_mae_deg_s"],
                               torch.tensor(.01*scale))
    torch.testing.assert_close(metrics["joint_seam_predicted_speed_deg_s"],
                               torch.tensor(.02*scale))
    torch.testing.assert_close(metrics["joint_seam_reference_speed_deg_s"],
                               torch.tensor(.01*scale))

    target_q[..., 2, :] = .02
    predicted_q[..., 2, :] = .03
    reconstruction = _metrics(
        root, body, root, body, target_q, skeleton, 25,
        predicted_q=predicted_q, history_q=torch.zeros(1, 27),
        seam_frame_index=2)
    torch.testing.assert_close(reconstruction["joint_seam_velocity_mae_deg_s"],
                               torch.tensor(.01*scale))


def test_generator_metrics_reuse_predicted_fk(skeleton, monkeypatch):
    motion, root, body, q, stats, support = _generator_fixture(skeleton)
    request = _request(torch.ones(1, 4, dtype=torch.bool), root, stats)
    batch = _batch(body, root, q, support, torch.zeros(1, 3, 27))

    def unexpected_fk(*args, **kwargs):
        raise AssertionError("generator metrics must reuse predicted FK")

    monkeypatch.setattr(skeleton, "forward", unexpected_fk)
    values = generator_metrics(motion, batch, request, stats, skeleton, 25)
    assert torch.isfinite(values).all()


def test_heading_dynamics_preserve_reference_turn_and_ignore_padding():
    history = torch.tensor([[0., .1]])
    target = torch.tensor([[.2, .3, .4, .5]])
    valid = torch.tensor([[True, True, True, False]])
    result = heading_dynamics_metrics(target, target, history, valid, 25)
    torch.testing.assert_close(result[:4], torch.zeros(4))
    assert result[4] > 140.
    torch.testing.assert_close(result[4], result[5])
    changed = target.clone()
    changed[:, -1] = -2.
    torch.testing.assert_close(
        heading_dynamics_metrics(changed, target, history, valid, 25), result)
    changed[:, 0] += .1
    result = heading_dynamics_metrics(changed, target, history, valid, 25)
    assert result[0] > 0 and result[1] > 0
    torch.testing.assert_close(result[2], torch.tensor(.1*180/math.pi))
    torch.testing.assert_close(result[3], result[2]*25)
