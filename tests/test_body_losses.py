import pytest
import torch

from md_pmg import local_motion as local
from md_pmg.body_losses import BodyLossConfig, body_loss
from md_pmg.config import ModelConfig, Network
from md_pmg.data import training_request
from md_pmg.features import CONTACT, MotionStatistics
from md_pmg.joint_motion import decode_joints
from md_pmg.local_motion import explicit
from md_pmg.tokenizer import Tokenizer


@pytest.fixture
def config():
    return ModelConfig(
        tokenizer=Network(32, 2, 4, 64),
        root=Network(32, 2, 4, 64),
        body=Network(32, 2, 4, 64),
    )


def _fixture(skeleton, config):
    config.decoder_representation = "joint_local_v2"
    stats = MotionStatistics(config)
    tokenizer = Tokenizer(config)
    batch_size, history, generation = 2, 4, 8
    frames = history+generation

    phase = torch.arange(frames)/config.fps
    q = (torch.sin(phase[:, None]*(.7+torch.arange(27)[None]/13))
         * .08+torch.arange(27)[None]*.002)
    q = q[None].expand(batch_size, -1, -1).clone()
    root_position = torch.stack((
        .01*torch.arange(frames)+.02*torch.sin(.6*phase),
        .015*torch.sin(.4*phase),
        .68+.01*torch.cos(.3*phase),
    ), -1)[None].expand(batch_size, -1, -1).clone()
    heading = .04*torch.arange(frames)+.08*torch.sin(.5*phase)
    roll = .025*torch.sin(.35*phase)
    quaternion = torch.stack((
        torch.cos(heading/2)*torch.cos(roll/2),
        torch.cos(heading/2)*torch.sin(roll/2),
        torch.sin(heading/2)*torch.sin(roll/2),
        torch.sin(heading/2)*torch.cos(roll/2),
    ), -1)[None].expand(batch_size, -1, -1).clone()
    position, rotation = skeleton.from_raw(q, root_position, quaternion)
    sample = dict(
        q=q, position=position, rotation=rotation,
        support_height=position[..., 28:, 2].clone(),
        support_id=torch.zeros(batch_size, frames, 4, dtype=torch.long),
        erp=torch.zeros(batch_size, 2, 8, 8),
        scene_id=torch.zeros(batch_size, dtype=torch.long),
    )
    sample = local.canonicalize(sample)
    sample["origin"] = torch.zeros(batch_size, 3)
    sample["yaw"] = torch.eye(3).expand(batch_size, 3, 3)
    request, batch = training_request(
        sample, history, generation, tokenizer, stats, config, spatial_drop=0.)

    # Known body/endpoint goals are exact. Root goals intentionally carry a
    # sentinel and must never enter this stage.
    conditions = explicit(batch["root"], batch["body"], batch["q"], stats)
    conditions[..., :5] = 12345.
    request.conditions = conditions
    request.known = torch.ones_like(conditions, dtype=torch.bool)
    batch["body"][..., CONTACT] = 1.
    batch["previous"] = (
        batch["previous"][0],
        torch.ones_like(batch["previous"][1]),
        batch["previous"][2],
    )
    batch["history_rotation"] = sample["rotation"][:, :history, 0]
    batch["reference_history_q"] = batch["history_q"].clone()
    batch["reference_history_rotation"] = batch["history_rotation"].clone()

    pose = stats.pose.normalize(local.body_pose(batch["body"], batch["q"]))
    decoded = torch.cat((pose, batch["body"][..., CONTACT]), -1)
    return stats, request, batch, decoded


class _IdentitySurface(torch.nn.Module):
    def forward(self, position, rotation):
        return position


class _SceneRecorder:
    def __init__(self):
        self.points = None

    def distance(self, points, scene_ids):
        self.points = points
        return points[..., 2]


def test_geometry_selection_matches_full_masked_loss_and_gradient(skeleton, config):
    stats, request, batch, decoded = _fixture(skeleton, config)
    decoded = decoded.clone().requires_grad_()
    time = torch.tensor([0, 9])
    scene = _SceneRecorder()
    kwargs = dict(batch=batch, request=request, stats=stats, skeleton=skeleton,
                  scene_geometry=scene, surface=_IdentitySurface(), weights=BodyLossConfig(),
                  fps=25, step=1000, time=time)
    path = batch["root"].clone()
    path[..., 2] -= 1.
    _, full = body_loss(batch["latent"], decoded, path, **kwargs)
    expected = torch.autograd.grad(full["penetration"], decoded)[0]
    _, selected = body_loss(batch["latent"], decoded, path, geometry_index=torch.tensor([0]), **kwargs)
    actual = torch.autograd.grad(selected["penetration"], decoded)[0]
    assert expected.abs().sum() > 0
    assert scene.points.shape[0] == 1
    torch.testing.assert_close(selected["penetration"], full["penetration"], rtol=0, atol=0)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    scene.points = None
    _, empty = body_loss(batch["latent"], decoded, path,
                         geometry_index=torch.empty(0, dtype=torch.long), **kwargs)
    assert empty["penetration"] == 0 and scene.points is None


def _call(stats, request, batch, decoded, root_path, skeleton, weights=None,
          time=None, surface=None, scene=None, pred_latent=None, diagnostics=None):
    if pred_latent is None:
        pred_latent = batch["latent"]
    if weights is None:
        weights = BodyLossConfig()
    return body_loss(
        pred_latent, decoded, root_path, batch, request, stats, skeleton,
        scene, surface, weights, 25, 1000, time=time,
        diagnostics=diagnostics)


def test_defaults_and_dynamic_zero_reconstruction(skeleton, config):
    weights = BodyLossConfig()
    assert weights.latent == 1. and weights.auxiliary_warmup == 1000
    assert weights.geometry_max_time == 2
    stats, request, batch, decoded = _fixture(skeleton, config)
    assert torch.diff(batch["q"], dim=1).std() > 1e-4
    diagnostics = []
    loss, terms = _call(
        stats, request, batch, decoded, batch["root"], skeleton,
        BodyLossConfig(sliding=0., penetration=0.), diagnostics=diagnostics)
    assert loss < 1e-8
    for name in ("latent", "joint", "root_rotation", "fk_position", "fk_rotation",
                 "joint_velocity", "reconstruction", "goal", "joint_seam", "tilt_seam"):
        assert terms[name].abs() < 1e-6, (name, terms[name])
    assert terms["ramp"] == 1
    assert diagnostics[0].shape == (13,)
    assert not diagnostics[0].requires_grad


def test_transport_preserves_root_relative_terms_and_reaches_scene(skeleton, config):
    stats, request, batch, decoded = _fixture(skeleton, config)
    turn = local.heading_matrix(torch.tensor([.35, -.5]))
    target = batch["root"]
    angle = (torch.atan2(target[..., 4], target[..., 3])
             +torch.tensor([.35, -.5])[:, None])
    root_path = torch.cat((
        (turn[:, None] @ target[..., :3, None]).squeeze(-1)
        +torch.tensor([[.7, -.4, .2], [-1., .3, -.1]])[:, None],
        torch.stack((angle.cos(), angle.sin()), -1),
    ), -1).detach().requires_grad_()
    scene = _SceneRecorder()
    _, terms = _call(
        stats, request, batch, decoded, root_path, skeleton,
        BodyLossConfig(sliding=0., penetration=.01), surface=_IdentitySurface(),
        scene=scene)
    for name in ("joint", "root_rotation", "fk_position", "fk_rotation"):
        assert terms[name].abs() < 1e-5, (name, terms[name])

    motion = decode_joints(decoded, target, stats, skeleton)
    delta = (torch.atan2(root_path[..., 4], root_path[..., 3])
             -torch.atan2(target[..., 4], target[..., 3]))
    rotation = local.heading_matrix(delta)
    expected = rotation[..., None, :, :] @ (
        motion.position-target[..., None, :3])[..., None]
    expected = expected.squeeze(-1)+root_path[..., None, :3]
    torch.testing.assert_close(scene.points, expected, atol=2e-5, rtol=1e-5)


def test_one_fk_and_gradient_ownership(skeleton, config, monkeypatch):
    import md_pmg.local_losses as local_losses

    stats, request, batch, decoded = _fixture(skeleton, config)
    decoded = decoded.detach().clone()
    decoded[:, 0, 0] += .1
    decoded.requires_grad_()
    pred_latent = (batch["latent"]+.2).detach().requires_grad_()
    root_path = batch["root"].clone().requires_grad_()
    calls = []
    original = local_losses.decode_joints

    def counted(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(local_losses, "decode_joints", counted)
    loss, _ = _call(
        stats, request, batch, decoded, root_path, skeleton,
        BodyLossConfig(penetration=0.), pred_latent=pred_latent)
    loss.backward()
    assert len(calls) == 1
    assert decoded.grad is not None and decoded.grad[..., 0].abs().sum() > 0
    assert pred_latent.grad is not None and pred_latent.grad.abs().sum() > 0
    assert root_path.grad is None


def test_seams_use_actual_and_reference_history_independently(skeleton, config):
    stats, request, batch, decoded = _fixture(skeleton, config)
    _, baseline = _call(
        stats, request, batch, decoded, batch["root"], skeleton,
        BodyLossConfig(penetration=0.))
    assert baseline["joint_seam"] < 1e-6
    assert baseline["tilt_seam"] < 1e-6

    changed_prediction = decoded.clone()
    changed_prediction[:, 0, 0] += .2
    _, predicted = _call(
        stats, request, batch, changed_prediction, batch["root"], skeleton,
        BodyLossConfig(penetration=0.))
    assert predicted["joint_seam"] > 1e-3

    actual_history = dict(batch)
    actual_history["history_q"] = batch["history_q"].clone()
    actual_history["history_q"][:, -1, 0] += .15
    _, actual = _call(
        stats, request, actual_history, decoded, batch["root"], skeleton,
        BodyLossConfig(penetration=0.))
    assert actual["joint_seam"] > 1e-3

    reference_history = dict(batch)
    reference_history["reference_history_q"] = batch["reference_history_q"].clone()
    reference_history["reference_history_q"][:, -1, 0] += .15
    _, reference = _call(
        stats, request, reference_history, decoded, batch["root"], skeleton,
        BodyLossConfig(penetration=0.))
    assert reference["joint_seam"] > 1e-3

    tilt = torch.eye(3).expand(2, 3, 3).clone()
    angle = .2
    tilt[:, 1, 1] = torch.cos(torch.tensor(angle))
    tilt[:, 1, 2] = -torch.sin(torch.tensor(angle))
    tilt[:, 2, 1] = torch.sin(torch.tensor(angle))
    tilt[:, 2, 2] = torch.cos(torch.tensor(angle))
    actual_tilt = dict(batch)
    actual_tilt["history_rotation"] = batch["history_rotation"].clone()
    actual_tilt["history_rotation"][:, -1] = (
        batch["history_rotation"][:, -1] @ tilt)
    _, tilt_actual = _call(
        stats, request, actual_tilt, decoded, batch["root"], skeleton,
        BodyLossConfig(penetration=0.))
    assert tilt_actual["tilt_seam"] > 1e-5

    reference_tilt = dict(batch)
    reference_tilt["reference_history_rotation"] = (
        batch["reference_history_rotation"].clone())
    reference_tilt["reference_history_rotation"][:, -1] = (
        batch["reference_history_rotation"][:, -1] @ tilt)
    _, tilt_reference = _call(
        stats, request, reference_tilt, decoded, batch["root"], skeleton,
        BodyLossConfig(penetration=0.))
    assert tilt_reference["tilt_seam"] > 1e-5


def test_goal_excludes_root_and_sliding_uses_gt_contact(skeleton, config):
    stats, request, batch, decoded = _fixture(skeleton, config)
    moved = dict(batch)
    root_path = batch["root"].clone()
    root_path[..., 0] += torch.arange(8)*.02
    root_path[..., 2] += .1
    _, baseline = _call(
        stats, request, batch, decoded, root_path, skeleton,
        BodyLossConfig(penetration=0.))

    changed_request = type(request)(**vars(request))
    changed_request.conditions = request.conditions.clone()
    changed_request.conditions[..., :5] = -999.
    changed_request.known = request.known.clone()
    changed_request.known[..., :5] = True
    silent_contact = decoded.clone()
    silent_contact[..., CONTACT.start:CONTACT.stop] = 0.
    _, changed = _call(
        stats, changed_request, moved, silent_contact, root_path, skeleton,
        BodyLossConfig(penetration=0.))
    torch.testing.assert_close(changed["goal"], baseline["goal"], atol=1e-7, rtol=0)
    torch.testing.assert_close(
        changed["sliding"], baseline["sliding"], atol=1e-7, rtol=0)
    assert baseline["sliding"] > 0


def test_invalid_frames_and_late_geometry_time_do_not_leak(skeleton, config):
    stats, request, batch, decoded = _fixture(skeleton, config)
    masked_request = type(request)(**vars(request))
    masked_request.generation_valid = request.generation_valid.clone()
    masked_request.generation_valid[:, -3:] = False
    pred_latent = batch["latent"].clone()
    weights = BodyLossConfig(penetration=0.)
    _, baseline = _call(
        stats, masked_request, batch, decoded, batch["root"], skeleton, weights,
        pred_latent=pred_latent)
    padded_decoded = decoded.clone()
    padded_decoded[:, -3:] += 5.
    padded_latent = pred_latent.clone()
    padded_latent[:, -1] += 5.
    _, padded = _call(
        stats, masked_request, batch, padded_decoded, batch["root"], skeleton,
        weights, pred_latent=padded_latent)
    for name in baseline:
        torch.testing.assert_close(
            padded[name], baseline[name], atol=2e-6, rtol=1e-6, msg=name)

    scene = _SceneRecorder()
    time = torch.tensor([0, 9])
    root_path = batch["root"].clone()
    late_path = root_path.clone()
    late_path[1, ..., 2] += 20.
    _, early = _call(
        stats, request, batch, decoded, root_path, skeleton,
        BodyLossConfig(sliding=.01, penetration=.01), time=time,
        surface=_IdentitySurface(), scene=scene)
    _, ignored = _call(
        stats, request, batch, decoded, late_path, skeleton,
        BodyLossConfig(sliding=.01, penetration=.01), time=time,
        surface=_IdentitySurface(), scene=scene)
    torch.testing.assert_close(
        ignored["sliding"], early["sliding"], atol=1e-7, rtol=0)
    torch.testing.assert_close(
        ignored["penetration"], early["penetration"], atol=1e-7, rtol=0)
