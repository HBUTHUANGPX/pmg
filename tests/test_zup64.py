import math

import pytest
import torch

from md_pmg.config import ModelConfig, LossConfig
from md_pmg.features import MotionStatistics, horizontal_position, matrix_to_6d
from md_pmg.local_motion import heading_matrix, heading, conditions


def test_zup_heading_and_root_condition():
    r = heading_matrix(torch.tensor(math.pi / 2))
    torch.testing.assert_close(r @ torch.tensor([1., 0., 0.]), torch.tensor([0., 1., 0.]), atol=1e-6, rtol=0)
    torch.testing.assert_close(heading(r), torch.tensor(math.pi / 2))
    torch.testing.assert_close(horizontal_position(torch.tensor([1., 2., 3.])), torch.tensor([1., 2., 0.]))
    root = torch.tensor([[[0., 0., 3., 1., 0.], [1., 2., 4., 1., 0.]]])
    torch.testing.assert_close(conditions(root, 1)[0, 0], torch.tensor([0., 1., 2., 3.]))


def test_checkpoint_coordinate_and_contact_contract():
    from dataclasses import asdict
    config = ModelConfig()
    assert config.latent_dim == 64 and config.levels == 64
    assert config.coordinate_frame == 'z_up'
    assert ModelConfig.from_checkpoint(asdict(config)).contact_head == 'raw_mse'
    old = asdict(config)
    del old['coordinate_frame']
    with pytest.raises(ValueError, match='coordinate'):
        ModelConfig.from_checkpoint(old)


@pytest.mark.parametrize('field,value', [('contact_head', 'logit_bce'), ('coordinate_frame', 'y_up'), ('latent_dim', 128)])
def test_generator_rejects_tokenizer_contract_mismatch(field, value):
    from dataclasses import replace
    config = ModelConfig(decoder_representation='joint_local_v2')
    config.validate_tokenizer(config)
    with pytest.raises(ValueError, match='contracts differ'):
        config.validate_tokenizer(replace(config, **{field: value}))


def test_bce_output_is_probability_once(config, skeleton):
    from md_pmg.joint_motion import decode_joints
    config.decoder_representation = 'joint_local_v2'
    config.contact_head = 'logit_bce'
    stats = MotionStatistics(config)
    root = torch.zeros(1, 4, 5)
    root[..., 3] = 1
    pose = torch.cat((torch.zeros(1, 4, 27), matrix_to_6d(torch.eye(3)).expand(1, 4, 6)), -1)
    logits = torch.tensor([-2., 0., 1., 3.]).expand(1, 4, 4)
    decoded = torch.cat((stats.pose.normalize(pose), logits), -1)
    actual = decode_joints(decoded, root, stats, skeleton)
    torch.testing.assert_close(actual.body[..., -4:], logits.sigmoid())


def test_anchor_detects_tilt_without_second_fk(config, skeleton):
    from md_pmg.data import features
    from md_pmg.local_motion import body_pose
    from md_pmg.local_losses import tokenizer_loss
    config.decoder_representation = 'joint_local_v2'
    stats = MotionStatistics(config)
    q = torch.zeros(1, 8, 27)
    p, r = skeleton(q, torch.zeros(1, 8, 3), torch.eye(3).expand(1, 8, 3, 3))
    sample = dict(position=p, rotation=r, q=q, support_height=p[..., 28:, 2], support_id=torch.zeros(1, 8, 4, dtype=torch.long))
    root, body = features(sample, config)
    pose = body_pose(body, q)
    a = math.radians(5)
    tilt = torch.tensor([[math.cos(a), 0., math.sin(a)], [0., 1., 0.], [-math.sin(a), 0., math.cos(a)]])
    pose[..., 27:] = matrix_to_6d(tilt)
    decoded = torch.cat((stats.pose.normalize(pose), body[..., -4:]), -1).requires_grad_()
    calls = []
    handle = skeleton.register_forward_hook(lambda *args: calls.append(1))
    loss, terms = tokenizer_loss(decoded, body, root, sample['support_id'], torch.ones(1, 8, dtype=torch.bool), stats, skeleton, LossConfig(anchor_position=.1, anchor_rotation=.1), 25, q, None)
    handle.remove()
    assert len(calls) == 1
    assert terms['fk_position'] < 1e-8 and terms['fk_rotation'] < 1e-8
    assert terms['anchor_position'] > .001 and terms['anchor_rotation'] > .001
    loss.backward()
    assert torch.isfinite(decoded.grad).all()


@pytest.mark.parametrize('device', ['cpu', 'cuda'])
def test_floor_distance_and_gradient_z_up(device):
    from md_pmg.geometry import SceneGeometry, support_query
    if device == 'cuda' and not torch.cuda.is_available():
        pytest.skip('CUDA unavailable')
    geometry = SceneGeometry([dict(planes=[], floor=1., excluded=0)]).to(device)
    point = torch.tensor([[[[.2, -.7, 1.5]]]], device=device, requires_grad=True)
    distance = geometry.distance(point, torch.tensor([0], device=device))
    gradient, = torch.autograd.grad(distance.sum(), point)
    torch.testing.assert_close(distance, point.new_tensor([[[.5]]]))
    torch.testing.assert_close(gradient, point.new_tensor([[[[0., 0., 1.]]]]))
    triangle = torch.tensor([[[-1., -1., .2], [1., -1., .2], [0., 1., .2]]])
    scene = dict(triangles=triangle, triangle_owners=torch.tensor([1]), floor=0., excluded=0)
    h, owner = support_query(torch.tensor([[0., 0., 4.], [0., 4., .7]], device=device), scene)
    torch.testing.assert_close(h.cpu(), torch.tensor([.2, 0.]))
    assert owner.tolist() == [1, 0]


def test_shared_anchor_rigid_transform_leaves_losses_unchanged():
    from md_pmg.features import quaternion_to_matrix
    predicted, truth = torch.randn(2, 8, 27, 3), torch.randn(2, 8, 27, 3)
    # A fixed FULL first-frame rotation, not just heading, and same origin.
    anchor = quaternion_to_matrix(torch.randn(2, 4))
    origin = torch.randn(2, 3)
    transform = lambda p: torch.einsum('bij,btnj->btni', anchor.transpose(-1, -2), p-origin[:, None, None])
    torch.testing.assert_close((predicted-truth).square().mean(), (transform(predicted)-transform(truth)).square().mean())
    a, b = quaternion_to_matrix(torch.randn(2, 8, 27, 4)), quaternion_to_matrix(torch.randn(2, 8, 27, 4))
    inverse = anchor[:, None, None].transpose(-1, -2)
    torch.testing.assert_close((a-b).square().sum((-1, -2)).mean()/6, (inverse@a-inverse@b).square().sum((-1, -2)).mean()/6)


def test_raw_fk_keeps_native_z_up(skeleton):
    from md_pmg.features import quaternion_to_matrix
    q, p, quaternion = torch.randn(2, 8, 27)*.1, torch.randn(2, 8, 3), torch.randn(2, 8, 4)
    expected = skeleton(q, p, quaternion_to_matrix(quaternion))
    actual = skeleton.from_raw(q, p, quaternion)
    for a, b in zip(actual, expected):
        torch.testing.assert_close(a, b, atol=0, rtol=0)
