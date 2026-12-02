import pytest
import torch

from md_pmg.config import LossConfig
from md_pmg.features import MotionStatistics, build_features, root_conditions
from md_pmg.tokenizer import Tokenizer


def sample_motion(skeleton, batch=2, frames=12):
    q = torch.randn(batch, frames, 27) * .15
    position = torch.randn(batch, frames, 3) * .1
    position[..., 2] += .7
    quaternion = torch.randn(batch, frames, 4)
    p, r = skeleton.from_raw(q, position, quaternion)
    root, body = build_features(p, r, p[..., 28:, 2],
                                torch.zeros(batch, frames, 4, dtype=torch.long))
    return q, root, body, p, r


def test_direct_decoder_output_width(config):
    model = Tokenizer(config)
    output, _, _ = model(torch.randn(2, 12, 385), torch.randn(2, 12, 4),
                          torch.ones(2, 12, dtype=torch.bool))
    assert output.shape == (2, 12, 137)


def test_joint_decode_truth_roundtrip(skeleton):
    from md_pmg.joint_motion import joint_target, decode_joints
    stats = MotionStatistics()
    q, root, body, p, r = sample_motion(skeleton)
    for module in (stats.body, stats.condition, stats.joint):
        module.mean.copy_(torch.randn_like(module.mean))
        module.variance.copy_(torch.rand_like(module.variance) + .1)
    condition = stats.condition.normalize(root_conditions(root))
    decoded = joint_target(condition, body, q, stats)
    motion = decode_joints(decoded, root, stats, skeleton)
    torch.testing.assert_close(motion.joint_pos, q)
    torch.testing.assert_close(motion.position, p, atol=1e-6, rtol=1e-5)
    torch.testing.assert_close(motion.rotation, r, atol=1e-6, rtol=1e-5)
    torch.testing.assert_close(motion.body, body, atol=2e-6, rtol=1e-5)


def test_direct_q_output_is_not_projected_or_clamped(skeleton, monkeypatch):
    from md_pmg.joint_motion import joint_target, decode_joints
    from md_pmg.inference import robot_output
    q, root, body, _, _ = sample_motion(skeleton)
    q[..., 0] = 12.
    stats = MotionStatistics()
    motion = decode_joints(joint_target(torch.zeros(2, 12, 4), body, q, stats),
                           root, stats, skeleton)
    def forbidden(*args, **kwargs):
        raise AssertionError("Joint output must not project rotations")
    monkeypatch.setattr(skeleton, "project_joints", forbidden)
    result = robot_output(root, motion, skeleton, origin=torch.ones(2, 3))
    torch.testing.assert_close(result["joint_pos"], q)
    expected, rotation = skeleton.to_robot(motion.position + 1, motion.rotation)
    torch.testing.assert_close(result["link_position"], expected)
    torch.testing.assert_close(result["link_rotation"], rotation)


def test_fk_loss_gradient_and_exact_truth(skeleton):
    from md_pmg.joint_motion import joint_target
    from md_pmg.losses import tokenizer_loss
    q, root, body, _, _ = sample_motion(skeleton)
    stats = MotionStatistics()
    condition = stats.condition.normalize(root_conditions(root))
    decoded = joint_target(condition, body, q, stats)
    valid = torch.ones(2, 12, dtype=torch.bool)
    support = torch.zeros(2, 12, 4, dtype=torch.long)
    weights = LossConfig(velocity_consistency=0, sliding=0)
    loss, terms = tokenizer_loss(decoded, condition, body, root, support, valid,
                                 stats, skeleton, weights, 25, target_q=q)
    assert loss < 1e-10
    changed = decoded.detach().clone()
    changed[..., 4:31] += .2
    changed.requires_grad_()
    loss, terms = tokenizer_loss(changed, condition, body, root, support, valid,
                                 stats, skeleton, weights, 25, target_q=q)
    assert terms["fk_position"] > 0 and terms["fk_rotation"] > 0
    grad = torch.autograd.grad(terms["fk_position"]+terms["fk_rotation"], changed)[0]
    assert torch.isfinite(grad).all() and grad[..., 4:31].abs().sum() > 0


def test_old_checkpoint_contract_rejected(config):
    from md_pmg.config import ModelConfig
    from dataclasses import asdict
    old = asdict(config)
    old.pop("decoder_representation", None)
    with pytest.raises(ValueError, match="joint_fk_v1"):
        ModelConfig.from_checkpoint(old)


def test_joint_fk_loss_uses_one_predicted_fk_and_no_projection(skeleton, monkeypatch):
    from md_pmg.joint_motion import joint_target
    from md_pmg.losses import tokenizer_loss
    q, root, body, _, _ = sample_motion(skeleton)
    stats = MotionStatistics()
    condition = stats.condition.normalize(root_conditions(root))
    decoded = joint_target(condition, body, q, stats).requires_grad_()
    calls = []
    handle = skeleton.register_forward_hook(lambda _m, args, _out: calls.append(args[0].shape))
    def forbidden(*args, **kwargs):
        raise AssertionError("No free FK or angle projection in loss")
    monkeypatch.setattr(skeleton, "free_positions", forbidden)
    monkeypatch.setattr(skeleton, "project_joints", forbidden)
    total, _ = tokenizer_loss(
        decoded, condition, body, root, torch.zeros(2, 12, 4, dtype=torch.long),
        torch.ones(2, 12, dtype=torch.bool), stats, skeleton, LossConfig(), 25, target_q=q)
    total.backward()
    handle.remove()
    assert calls == [q.shape]
    assert torch.isfinite(decoded.grad).all()


def test_joint_loss_unequal_microbatch_gradients_and_padding(skeleton):
    from md_pmg.joint_motion import joint_target
    from md_pmg.losses import tokenizer_loss
    q, root, body, _, _ = sample_motion(skeleton, batch=3)
    stats = MotionStatistics()
    condition = stats.condition.normalize(root_conditions(root))
    prediction = (joint_target(condition, body, q, stats)+.03).requires_grad_()
    valid = torch.ones(3, 12, dtype=torch.bool)
    valid[:, -4:] = False
    support = torch.zeros(3, 12, 4, dtype=torch.long)
    def loss(index):
        return tokenizer_loss(
            prediction[index], condition[index], body[index], root[index], support[index],
            valid[index], stats, skeleton, LossConfig(), 25, target_q=q[index])[0]
    whole = loss(slice(None))
    split = loss(slice(0, 1))/3 + loss(slice(1, 3))*2/3
    torch.testing.assert_close(whole, split)
    first = torch.autograd.grad(whole, prediction, retain_graph=True)[0]
    second = torch.autograd.grad(split, prediction)[0]
    torch.testing.assert_close(first, second, atol=2e-5, rtol=1e-4)
    assert torch.count_nonzero(first[:, -4:]) == 0


def test_horizontal_shift_changes_fk_not_joint_or_body(skeleton):
    from md_pmg.joint_motion import joint_target, decode_joints
    q, root, body, _, _ = sample_motion(skeleton)
    stats = MotionStatistics()
    decoded = joint_target(torch.zeros(2, 12, 4), body, q, stats)
    before = decode_joints(decoded, root, stats, skeleton)
    shift = torch.tensor([2., -3., 0.])
    changed_root = root.clone()
    changed_root[..., :3] += shift
    after = decode_joints(decoded, changed_root, stats, skeleton)
    torch.testing.assert_close(after.joint_pos, before.joint_pos)
    torch.testing.assert_close(after.position, before.position+shift)
    torch.testing.assert_close(after.body, before.body, atol=1e-6, rtol=1e-5)


def test_degenerate_root_rotation_is_valid():
    from md_pmg.features import rotation_6d_to_matrix
    value = torch.tensor([[0., 0., 0., 0., 0., 0.],
                          [1., 0., 0., 2., 0., 0.]], requires_grad=True)
    rotation = rotation_6d_to_matrix(value)
    torch.testing.assert_close(rotation.transpose(-1, -2) @ rotation,
                               torch.eye(3).expand(2, 3, 3))
    torch.testing.assert_close(rotation.det(), torch.ones(2))
    rotation.sum().backward()
    assert torch.isfinite(value.grad).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for BF16 path")
def test_bf16_decoder_fp32_fk_has_finite_gradients(config, skeleton):
    from md_pmg.joint_motion import decode_joints
    from md_pmg.losses import tokenizer_loss
    q, root, body, _, _ = sample_motion(skeleton)
    q, root, body = q.cuda(), root.cuda(), body.cuda()
    skeleton = skeleton.cuda()
    stats = MotionStatistics().cuda()
    model = Tokenizer(config).cuda()
    condition = stats.condition.normalize(root_conditions(root))
    valid = torch.ones(2, 12, device="cuda", dtype=torch.bool)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        decoded, _, _ = model(stats.body.normalize(body), condition, valid)
        motion = decode_joints(decoded, root, stats, skeleton)
    assert decoded.dtype == torch.bfloat16 and motion.position.dtype == torch.float32
    total, _ = tokenizer_loss(
        decoded, condition, body, root, torch.zeros(2, 12, 4, device="cuda", dtype=torch.long),
        valid, stats, skeleton, LossConfig(), 25, target_q=q)
    total.backward()
    assert torch.isfinite(total)
    assert all(p.grad is not None and torch.isfinite(p.grad).all()
               for p in model.parameters())
