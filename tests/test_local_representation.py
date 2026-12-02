import torch

from md_pmg import local_motion as local
from md_pmg.features import matrix_to_6d


def test_local_endpoint_writer_does_not_overwrite_pose():
    import pytest
    from md_pmg.inference import set_link_condition, set_local_link_condition
    values = torch.zeros(1, 4, 74)
    known = torch.zeros_like(values, dtype=torch.bool)
    p = torch.tensor([[.2, .3, .4]])
    set_local_link_condition(values, known, 0, 9, position=p,
                             rotation=torch.eye(3)[None])
    torch.testing.assert_close(values[:, 0, 38:41], p)
    assert known[:, 0, 38:47].all() and not known[..., :38].any()
    with pytest.raises(ValueError, match="set_local_link_condition"):
        set_link_condition(values, known, 0, 9, position=p)


def test_export_restores_scene_position_and_rotation(config, skeleton):
    from md_pmg.features import MotionStatistics
    from md_pmg.data import features
    from md_pmg.joint_motion import decode_joints
    from md_pmg.inference import robot_output
    config.decoder_representation = "joint_local_v2"
    sample = fixture(skeleton)
    transform = local.heading_matrix(torch.tensor([1.2, -.7]))
    sample["position"] = transform[:, None, None] @ sample["position"][..., None]
    sample["position"] = sample["position"].squeeze(-1)+torch.tensor([10., 20., 100.])
    sample["rotation"] = transform[:, None, None] @ sample["rotation"]
    sample["support_height"] += 100.
    canonical = local.canonicalize(sample)
    root, body = features(canonical, config)
    stats = MotionStatistics(config)
    decoded = torch.cat((local.body_pose(body, sample["q"]), body[..., -4:]), -1)
    motion = decode_joints(decoded, root, stats, skeleton)
    output = robot_output(root, motion, skeleton, canonical["origin"], canonical["yaw"])
    expected_p, expected_r = skeleton.to_robot(sample["position"], sample["rotation"])
    torch.testing.assert_close(output["link_position"], expected_p, atol=2e-5, rtol=1e-5)
    torch.testing.assert_close(output["link_rotation"], expected_r, atol=2e-6, rtol=1e-5)


@torch.no_grad()
def test_replanning_reencodes_executed_physical_history(config, skeleton):
    from md_pmg.features import MotionStatistics
    from md_pmg.tokenizer import Tokenizer
    from md_pmg.generator import Generator
    from md_pmg.joint_motion import decode_joints
    config.decoder_representation = "joint_local_v2"
    stats = MotionStatistics(config)
    model = Generator(config, Tokenizer(config), stats).eval()
    sample = fixture(skeleton)
    q = sample["q"][:, :8]
    p = sample["position"][:, :8, 0]
    r = sample["rotation"][:, :8, 0]
    for _ in range(3):
        values = q.new_zeros(2, 8, 74)
        known = torch.zeros_like(values, dtype=torch.bool)
        values[:, -1, :3] = p[:, -1]
        angle = local.heading(r[:, -1])
        values[:, -1, 3:5] = torch.stack((angle.cos(), angle.sin()), -1)
        known[:, -1, :5] = True
        request, frame = local.make_local_request(
            model.tokenizer, stats, q, p, r, values, known, 8,
            q.new_zeros(2, 2, 40, 40))  # Explicitly absent ERP for this interface test.
        physical_history = stats.root.denormalize(request.history_root)
        torch.testing.assert_close(physical_history[:, 0, :3], torch.zeros(2, 3), atol=1e-6, rtol=0)
        root, _, decoded = model.generate(request, steps=4)
        motion = decode_joints(decoded, stats.root.denormalize(root), stats, skeleton)
        world_p = torch.einsum("btc,bcd->btd",
                              motion.position[:, :4, 0]+frame["origin"][:, None], frame["yaw"])
        world_r = frame["yaw"][:, None].transpose(-1, -2) @ motion.rotation[:, :4, 0]
        q = torch.cat((q, motion.joint_pos[:, :4]), 1)[:, -8:]
        p = torch.cat((p, world_p), 1)[:, -8:]
        r = torch.cat((r, world_r), 1)[:, -8:]
        assert torch.isfinite(q).all() and torch.isfinite(p).all() and torch.isfinite(r).all()


def fixture(skeleton):
    q = torch.randn(2, 12, 27) * .1
    p = torch.randn(2, 12, 3) * .03
    p[..., 2] += .7
    quat = torch.zeros(2, 12, 4)
    quat[..., 0] = 1
    quat[..., 1:] = torch.randn(2, 12, 3)*.1
    points, rotations = skeleton.from_raw(q, p, quat)
    return dict(q=q, position=points, rotation=rotations,
                support_height=points[..., 28:, 2].clone(),
                support_id=torch.zeros(2, 12, 4, dtype=torch.long))


def test_first_frame_canonicalization_is_invariant_and_invertible(skeleton):
    original = fixture(skeleton)
    changed = {k: v.clone() for k, v in original.items()}
    transform = local.heading_matrix(torch.tensor([1.2, -2.1]))
    shift = torch.tensor([[10., 100., -20.], [-20., -100., 30.]])
    changed["position"] = torch.einsum("bij,btnj->btni", transform, original["position"]) + shift[:, None, None]
    changed["rotation"] = transform[:, None, None] @ original["rotation"]
    changed["support_height"] += shift[:, None, 2:3]
    a, b = local.canonicalize(original), local.canonicalize(changed)
    torch.testing.assert_close(a["position"], b["position"], atol=2e-5, rtol=1e-4)
    torch.testing.assert_close(a["rotation"], b["rotation"], atol=1e-6, rtol=1e-5)
    torch.testing.assert_close(a["support_height"], b["support_height"], atol=2e-5, rtol=1e-4)
    assert a["position"][:, 0, 0].abs().max() < 1e-6
    restored = torch.einsum("btnc,bcd->btnd", b["position"] + b["origin"][:, None, None], b["yaw"])
    torch.testing.assert_close(restored, changed["position"], atol=2e-5, rtol=1e-5)


def test_joint_tilt_pose_does_not_encode_root_translation_or_heading(skeleton):
    sample = fixture(skeleton)
    rotation = sample["rotation"][..., 0, :, :]
    pose = local.pose_features(sample["q"], rotation)
    transform = local.heading_matrix(torch.tensor([1.2, -2.1]))[:, None]
    other = local.pose_features(sample["q"], transform @ rotation)
    assert pose.shape == (2, 12, 33)
    torch.testing.assert_close(pose, other, atol=1e-6, rtol=1e-5)
    torch.testing.assert_close(pose[..., :27], sample["q"])


def test_relative_fk_is_independent_of_root_pose(skeleton):
    sample = fixture(skeleton)
    p, r = local.relative_geometry(sample["position"], sample["rotation"])
    q = sample["q"]
    expected_p, expected_r = skeleton(q, torch.zeros_like(q[..., :3]),
                                     torch.eye(3).expand(*q.shape[:2], 3, 3))
    torch.testing.assert_close(p, expected_p, atol=1e-6, rtol=1e-5)
    torch.testing.assert_close(r, expected_r, atol=1e-6, rtol=1e-5)


def test_local_tokenizer_truth_decode_and_gradients(config, skeleton):
    from md_pmg.features import MotionStatistics
    from md_pmg.data import features
    from md_pmg.joint_motion import decode_joints
    config.decoder_representation = "joint_local_v2"
    sample = local.canonicalize(fixture(skeleton))
    root, body = features(sample, config)
    stats = MotionStatistics(config)
    pose = local.body_pose(body, sample["q"])
    decoded = torch.cat((stats.pose.normalize(pose), body[..., -4:]), -1).requires_grad_()
    motion = decode_joints(decoded, root, stats, skeleton)
    torch.testing.assert_close(motion.position, sample["position"], atol=1e-6, rtol=1e-5)
    torch.testing.assert_close(motion.rotation, sample["rotation"], atol=1e-6, rtol=1e-5)
    grad = torch.autograd.grad(motion.position.square().mean(), decoded)[0]
    assert torch.isfinite(grad).all() and grad[..., :27].abs().sum() > 0


def test_local_generator_shapes_and_backward(config, skeleton):
    from md_pmg.features import MotionStatistics
    from md_pmg.data import training_request
    from md_pmg.tokenizer import Tokenizer
    from md_pmg.generator import Generator
    config.decoder_representation = "joint_local_v2"
    sample = local.canonicalize(fixture(skeleton))
    sample.update(erp=torch.zeros(2, 2, 40, 40), scene_id=torch.zeros(2, dtype=torch.long))
    stats = MotionStatistics(config)
    model = Generator(config, Tokenizer(config), stats)
    request, batch = training_request(sample, 4, 8, model.tokenizer, stats, config)
    assert request.conditions.shape == (2, 8, 74)
    root, z, decoded = model(request, batch["latent"])
    assert decoded.shape == (2, 8, 37)
    (root.square().mean()+decoded.square().mean()+z.square().mean()).backward()
    assert model.root.output.weight.grad.abs().sum() > 0
    assert model.body.output.weight.grad.abs().sum() > 0
    assert all(p.grad is None for p in model.tokenizer.parameters())


def test_local_truth_loss_zero_and_fk_independent_of_root(config, skeleton):
    from md_pmg.features import MotionStatistics, root_conditions
    from md_pmg.data import features
    from md_pmg.losses import tokenizer_loss
    from md_pmg.config import LossConfig
    config.decoder_representation = "joint_local_v2"
    sample = local.canonicalize(fixture(skeleton))
    root, body = features(sample, config)
    stats = MotionStatistics(config)
    decoded = torch.cat((stats.pose.normalize(local.body_pose(body, sample["q"])),
                         body[..., -4:]), -1).requires_grad_()
    valid = torch.ones(2, 12, dtype=torch.bool)
    weights = LossConfig(sliding=0)
    loss, terms = tokenizer_loss(decoded, torch.zeros(2, 12, 4), body, root,
                                 sample["support_id"], valid, stats, skeleton,
                                 weights, 25, target_q=sample["q"])
    assert loss < 1e-8
    perturbed = decoded.detach().clone()
    perturbed[..., 0] += .1
    perturbed.requires_grad_()
    loss, terms = tokenizer_loss(perturbed, torch.zeros(2, 12, 4), body, root,
                                 sample["support_id"], valid, stats, skeleton,
                                 weights, 25, target_q=sample["q"])
    assert terms["joint"] > 0 and terms["fk_rotation"] > 0
    loss.backward()
    assert torch.isfinite(perturbed.grad).all()


def test_generator_geometry_loss_reaches_both_branches(config, skeleton):
    from md_pmg.features import MotionStatistics
    from md_pmg.config import LossConfig
    from md_pmg.data import training_request
    from md_pmg.tokenizer import Tokenizer
    from md_pmg.generator import Generator
    from md_pmg.losses import generator_loss
    config.decoder_representation = "joint_local_v2"
    sample = local.canonicalize(fixture(skeleton))
    sample.update(erp=torch.zeros(2, 2, 40, 40), scene_id=torch.zeros(2, dtype=torch.long))
    stats = MotionStatistics(config)
    model = Generator(config, Tokenizer(config), stats)
    request, batch = training_request(sample, 4, 8, model.tokenizer, stats, config)
    root, z, decoded = model(request, batch["latent"])
    loss, terms = generator_loss(root, z, decoded, batch, request, stats, skeleton,
                                 None, None, LossConfig(penetration=0), 25, 1000)
    assert torch.isfinite(loss)
    loss.backward()
    for branch in (model.root, model.body):
        assert torch.isfinite(branch.output.weight.grad).all()
        assert branch.output.weight.grad.abs().sum() > 0


def test_online_request_matches_training_local_history(config, skeleton):
    from md_pmg.features import MotionStatistics
    from md_pmg.data import features, training_request
    from md_pmg.tokenizer import Tokenizer
    config.decoder_representation = "joint_local_v2"
    source = fixture(skeleton)
    sample = local.canonicalize(source)
    sample.update(erp=torch.zeros(2, 2, 40, 40), scene_id=torch.zeros(2, dtype=torch.long))
    stats = MotionStatistics(config)
    tokenizer = Tokenizer(config)
    expected, _ = training_request(sample, 4, 8, tokenizer, stats, config)
    request, transform = local.make_local_request(
        tokenizer, stats, source["q"][:, :4], source["position"][:, :4, 0],
        source["rotation"][:, :4, 0], torch.zeros(2, 8, 74),
        torch.zeros(2, 8, 74, dtype=torch.bool), 8, sample["erp"])
    torch.testing.assert_close(request.history_latent, expected.history_latent)
    torch.testing.assert_close(request.history_root, expected.history_root, atol=1e-6, rtol=1e-5)
    torch.testing.assert_close(transform["origin"], sample["origin"])
    torch.testing.assert_close(transform["yaw"], sample["yaw"])


def test_root_heading_has_single_owner(config, skeleton):
    from md_pmg.features import MotionStatistics
    from md_pmg.joint_motion import decode_joints
    config.decoder_representation = "joint_local_v2"
    stats = MotionStatistics(config)
    q = torch.zeros(2, 12, 27)
    # Deliberately contaminate Decoder's tilt with a second heading.
    rotation = local.heading_matrix(torch.ones(2, 12)*1.3)
    pose = torch.cat((q, matrix_to_6d(rotation)), -1)
    output = torch.cat((stats.pose.normalize(pose), torch.zeros(2, 12, 4)), -1)
    root = torch.zeros(2, 12, 5)
    root[..., 3], root[..., 4] = .6, .8
    motion = decode_joints(output, root, stats, skeleton)
    torch.testing.assert_close(local.heading(motion.rotation[..., 0, :, :]),
                               torch.atan2(root[..., 4], root[..., 3]), atol=1e-6, rtol=1e-5)


def test_support_contacts_survive_origin_change(config, skeleton):
    from md_pmg.data import features
    source = fixture(skeleton)
    for key in ("q", "position", "rotation", "support_height", "support_id"):
        source[key] = source[key][:, :1].expand_as(source[key]).clone()
    _, old_body = features(source, config)
    config.decoder_representation = "joint_local_v2"
    _, new_body = features(local.canonicalize(source), config)
    assert old_body[..., -4:].all()
    torch.testing.assert_close(old_body[..., -4:], new_body[..., -4:])
