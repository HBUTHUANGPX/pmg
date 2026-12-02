from dataclasses import replace

import torch

from md_pmg.config import LossConfig
from md_pmg.data import training_request
from md_pmg.features import MotionStatistics, build_features, matrix_to_6d, rotation_6d_to_matrix
from md_pmg.generator import Request
from md_pmg.joint_motion import JOINT, ROOT_ROTATION, joint_target
from md_pmg.losses import generator_loss
from md_pmg.tokenizer import Tokenizer


def _inputs(skeleton, history=8, generation=12):
    batch_size, frames = 1, history+generation
    q = torch.zeros(batch_size, frames, 27)
    position, rotation = skeleton.from_raw(
        q, torch.zeros(batch_size, frames, 3),
        torch.tensor([1., 0., 0., 0.]).expand(batch_size, frames, 4))
    support_height = torch.zeros(batch_size, frames, 4)
    support_id = torch.full((batch_size, frames, 4), -1, dtype=torch.long)
    root_history, _ = build_features(
        position[:, :history], rotation[:, :history],
        support_height[:, :history], support_id[:, :history])
    root, body = build_features(
        position[:, history:], rotation[:, history:],
        support_height[:, history:], support_id[:, history:])
    future_q = q[:, history:]
    condition = torch.zeros(batch_size, generation, 4)
    decoded = joint_target(condition, body, future_q, MotionStatistics()).requires_grad_()
    request = Request(
        MotionStatistics().root.normalize(root_history),
        torch.zeros(batch_size, history//4, 64),
        torch.ones(batch_size, history, dtype=torch.bool),
        torch.zeros(batch_size, generation, 390),
        torch.zeros(batch_size, generation, 390, dtype=torch.bool),
        torch.ones(batch_size, generation, dtype=torch.bool),
        torch.zeros(batch_size, 2, 40, 40),
        torch.zeros(batch_size, 1, 4096),
        torch.ones(batch_size, 1, dtype=torch.bool),
        root_history[:, 0, 3:5])
    batch = dict(
        root=root,
        body=body,
        q=future_q,
        history_q=q[:, :history],
        latent=torch.zeros(batch_size, generation//4, 64),
        support_id=support_id[:, history:],
        previous=(position[:, history-1, 28:], torch.zeros(batch_size, 4, dtype=torch.bool),
                  support_id[:, history-1]),
        origin=torch.zeros(batch_size, 3),
        yaw=torch.eye(3).expand(batch_size, 3, 3),
        scene_id=torch.zeros(batch_size, dtype=torch.long),
    )
    stats = MotionStatistics()
    pred_root = stats.root.normalize(root)
    pred_latent = batch["latent"]
    return pred_root, pred_latent, decoded, batch, request, stats


def _run(skeleton, weights, decoded=None, valid=None, batch=None, diagnostics=None):
    pred_root, pred_latent, base_decoded, base_batch, request, stats = _inputs(skeleton)
    if decoded is None:
        decoded = base_decoded
    if batch is None:
        batch = base_batch
    if valid is None:
        valid = request.generation_valid
    if valid is not request.generation_valid:
        request = replace(request, generation_valid=valid)
    return generator_loss(
        pred_root, pred_latent, decoded, batch, request, stats, skeleton,
        None, None, weights, 25, 2000, diagnostics=diagnostics)


def _only(**overrides):
    values = dict(joint=0., root_rotation=0., fk_position=0., fk_rotation=0.,
                  velocity=0., acceleration=0., velocity_consistency=0., sliding=0.,
                  penetration=0., heading=0., joint_seam=0.)
    values.update(overrides)
    return LossConfig(**values)


def _turn_root(decoded, angle):
    angle = decoded.new_tensor(angle)
    c, s = angle.cos(), angle.sin()
    yaw = torch.eye(3, device=decoded.device)
    yaw[0, 0], yaw[0, 1], yaw[1, 0], yaw[1, 1] = c, -s, s, c
    changed = decoded.detach().clone()
    rotation = rotation_6d_to_matrix(changed[..., ROOT_ROTATION])
    changed[..., ROOT_ROTATION] = matrix_to_6d(yaw @ rotation)
    return changed


def _old_total(terms, weights, step=2000):
    joint_keys = ("joint", "root_rotation", "fk_position", "fk_rotation")
    ramp = min(1., step/max(weights.auxiliary_warmup, 1))
    return (20/84*terms["root"] + 64/84*terms["latent"] + terms["body"] + terms["goal"]
            + sum(getattr(weights, key)*terms[key] for key in joint_keys)
            + weights.velocity*terms["velocity"] + weights.acceleration*terms["acceleration"]
            + ramp*(weights.velocity_consistency*terms["velocity_consistency"]
                    + weights.sliding*terms["sliding"] + weights.penetration*terms["penetration"]))


def test_default_weights_and_perfect_motion_zero_new_terms(skeleton):
    weights = LossConfig(penetration=0.)
    assert weights.heading == 0. and weights.joint_seam == 0.
    loss, terms = _run(skeleton, weights)
    torch.testing.assert_close(terms["heading"], torch.tensor(0.), atol=1e-12, rtol=0)
    torch.testing.assert_close(terms["joint_seam"], torch.tensor(0.), atol=1e-12, rtol=0)
    torch.testing.assert_close(loss, torch.zeros_like(loss))
    assert list(terms)[-2:] == ["heading", "joint_seam"]


def test_wrong_fk_heading_with_correct_root_branch_is_penalized(skeleton):
    baseline = _inputs(skeleton)[2]
    changed = _turn_root(baseline, torch.pi/2)
    changed.requires_grad_()
    _, terms = _run(skeleton, _only(heading=1.), changed)
    assert terms["root"] == 0
    torch.testing.assert_close(terms["heading"], torch.tensor(2.))


def test_first_frame_q_boundary_mismatch_is_penalized(skeleton):
    baseline = _inputs(skeleton)[2]
    changed = baseline.detach().clone()
    changed[..., 0, JOINT.start+18] += .3  # Right knee velocity differs across the seam.
    changed.requires_grad_()
    _, terms = _run(skeleton, _only(joint_seam=1.), changed)
    torch.testing.assert_close(terms["heading"], torch.tensor(0.), atol=1e-12, rtol=0)
    torch.testing.assert_close(terms["joint_seam"], torch.tensor((.3*25-.5)/27))


def test_equivalent_wrapped_joint_angles_have_zero_terms(skeleton):
    pred_root, pred_latent, decoded, batch, request, stats = _inputs(skeleton)
    wrapped = _turn_root(decoded, 2*torch.pi)
    _, terms = generator_loss(
        pred_root, pred_latent, wrapped, batch, request, stats, skeleton,
        None, None, LossConfig(penetration=0.), 25, 2000)
    torch.testing.assert_close(terms["heading"], torch.tensor(0.), atol=1e-6, rtol=0)
    torch.testing.assert_close(terms["joint_seam"], torch.tensor(0.), atol=1e-6, rtol=0)


def test_padded_frames_are_excluded_from_heading(skeleton):
    baseline = _inputs(skeleton)[2]
    changed = baseline.detach().clone()
    changed[:, -4:] = _turn_root(changed[:, -4:], .4)
    valid = torch.ones(1, 12, dtype=torch.bool)
    valid[:, -4:] = False
    _, unmasked = _run(skeleton, _only(heading=1.), changed)
    assert unmasked["heading"] > .01
    _, terms = _run(skeleton, _only(heading=1.), changed, valid=valid)
    torch.testing.assert_close(terms["heading"], torch.tensor(0.), atol=1e-12, rtol=0)


def test_new_terms_have_finite_nonzero_motion_gradients(skeleton):
    baseline = _inputs(skeleton)[2]
    changed = baseline.detach().clone()
    changed[..., 0, JOINT.start+18] += .3
    changed.requires_grad_()
    _, terms = _run(skeleton, _only(heading=1., joint_seam=1.), changed)
    gradient = torch.autograd.grad(terms["heading"]+terms["joint_seam"], changed)[0]
    assert torch.isfinite(gradient).all()
    assert gradient[:, 0].abs().sum() > 0


def test_heading_alone_has_nonzero_finite_gradient(skeleton):
    changed = _turn_root(_inputs(skeleton)[2], .3)
    changed.requires_grad_()
    _, terms = _run(skeleton, _only(heading=1.), changed)
    gradient = torch.autograd.grad(terms["heading"], changed)[0]
    assert torch.isfinite(gradient).all()
    assert terms["heading"] > .01
    assert gradient[..., ROOT_ROTATION].abs().sum() > .1


def test_zero_weights_preserve_old_total(skeleton):
    baseline = _inputs(skeleton)[2]
    changed = baseline.detach().clone()
    changed[..., 0, JOINT.start+18] += .3
    weights = LossConfig(penetration=0.)
    loss, terms = _run(skeleton, weights, changed)
    torch.testing.assert_close(loss, _old_total(terms, weights))


def test_generator_loss_reuses_one_predicted_fk(skeleton):
    inputs = _inputs(skeleton)
    calls = []
    handle = skeleton.register_forward_hook(lambda _module, args, _output: calls.append(args[0].shape))
    try:
        pred_root, pred_latent, decoded, batch, request, stats = inputs
        generator_loss(pred_root, pred_latent, decoded, batch, request, stats, skeleton,
                       None, None, LossConfig(penetration=0.), 25, 2000)
    finally:
        handle.remove()
    assert calls == [inputs[2][..., JOINT].shape]


def test_generator_diagnostics_receive_cached_truth_geometry(skeleton, monkeypatch):
    import md_pmg.metrics as metrics
    received = []

    def collect(motion, batch, request, stats, module, fps, geometry):
        received.append(geometry)
        return torch.zeros(3)

    monkeypatch.setattr(metrics, "generator_metrics", collect, raising=False)
    diagnostics = []
    _run(skeleton, LossConfig(penetration=0.), diagnostics=diagnostics)
    assert len(received) == 1 and len(received[0]) == 2
    torch.testing.assert_close(diagnostics[0], torch.zeros(3))


def test_training_request_exposes_history_q(skeleton, config):
    history, generation = 8, 12
    q = torch.linspace(-.2, .2, (history+generation)*27).reshape(1, history+generation, 27)
    position, rotation = skeleton.from_raw(
        q, torch.zeros(1, history+generation, 3),
        torch.tensor([1., 0., 0., 0.]).expand(1, history+generation, 4))
    sample = dict(
        q=q,
        position=position,
        rotation=rotation,
        support_height=torch.zeros(1, history+generation, 4),
        support_id=torch.full((1, history+generation, 4), -1, dtype=torch.long),
        erp=torch.zeros(1, 2, 40, 40),
        origin=torch.zeros(1, 3),
        yaw=torch.eye(3)[None],
        scene_id=torch.zeros(1, dtype=torch.long),
    )
    tokenizer = Tokenizer(config)
    _, batch = training_request(sample, history, generation, tokenizer,
                                MotionStatistics(), config, spatial_drop=0.)
    torch.testing.assert_close(batch["history_q"], q[:, :history])
