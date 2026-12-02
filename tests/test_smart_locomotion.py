"""CPU contracts: no checkpoint, GPU, renderer, or future reference required."""
import math
from types import SimpleNamespace

import pytest
import torch

from motionbricks_rx.locomotion.planner import Command, MotionFrames
from md_pmg.features import matrix_to_6d
from md_pmg.local_motion import heading_matrix
from md_pmg.smart_locomotion import (
    SmartGenerator, endpoint_conditions, select_standing_frame, world_frames,
)


@pytest.mark.parametrize('command,end', [
    (Command(forward=1, speed=1), [2., 0.]),
    (Command(forward=1, heading=math.pi/2, speed=1), [0., 2.]),
    (Command(left=1, speed=.5), [0., 1.]),
    (Command(heading=math.pi/2), [0., 0.]),
    (Command(forward=1, left=1, speed=1), [math.sqrt(2), math.sqrt(2)]),
])
def test_integrated_endpoint_velocity_and_terrain(command, end):
    root = torch.tensor([0., 0., .7, 1., 0.])
    def support(points):
        assert points.shape == (1, 4, 3)  # Only the four desired XYs.
        return points[..., 0]*.1 + .2
    values, known = endpoint_conditions(root, command, 52, 25, .7, support)
    torch.testing.assert_close(values[0, 49, :2], torch.tensor(end), atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(values[0, -4:, 2], values[0, -4:, 0]*.1 + .9)
    assert known[0, -4:, :5].all()
    assert known.sum() == 20 and not known[..., 5:].any()
    assert not values[0, :-4].any()


def test_heading_takes_shortest_arc():
    angle = math.radians(179)
    root = torch.tensor([0., 0., .7, math.cos(angle), math.sin(angle)])
    values, _ = endpoint_conditions(root, Command(heading=-angle), 28, 25, .7,
                                    lambda p: p[..., 2]*0)
    yaw = torch.atan2(values[0, -4:, 4], values[0, -4:, 3])
    delta = torch.atan2(torch.sin(yaw-angle), torch.cos(yaw-angle))
    assert (delta > 0).all() and (delta <= math.radians(2)+1e-6).all()


def test_velocity_targets_are_world_yaw_translation_equivariant():
    current = torch.tensor([0., 0., .7, 1., 0.])
    values, _ = endpoint_conditions(current, Command(forward=1, heading=.4), 52, 25,
                                    .7, lambda p: p[..., 2]*0)
    turn = heading_matrix(torch.tensor(.8))
    offset = torch.tensor([3., -4., 2.])
    changed = torch.cat((current[:3]+offset, torch.tensor([math.cos(.8), math.sin(.8)])))
    moved, _ = endpoint_conditions(changed, Command(forward=1, heading=1.2), 52, 25,
                                   .7, lambda p: torch.full(p.shape[:-1], 2.))
    torch.testing.assert_close(moved[0, -4:, :3], values[0, -4:, :3] @ turn.T+offset)
    torch.testing.assert_close(moved[0, -4:, 3:5], values[0, -4:, 3:5] @ turn[:2, :2].T)


def idle_clip():
    position = torch.zeros(20, 32, 3)
    position[:, 0, 2] = .7
    return dict(q=torch.zeros(20, 27), position=position,
                rotation=torch.eye(3).expand(20, 32, 3, 3).clone(),
                scene={'floor': 0.})


def test_standing_selection_excludes_initial_jump_and_requires_run():
    clip = idle_clip()
    clip['position'][:9, :, 2] += 2
    index = select_standing_frame(clip)
    assert index >= 10
    clip['position'][:, :, 2] += 2
    with pytest.raises(ValueError, match='supported upright'):
        select_standing_frame(clip)


def test_standing_uses_cached_support_and_rejects_fast_joints():
    clip = idle_clip()
    clip['position'][..., 2] += 3
    clip['support_height'] = torch.full((20, 4), 3.)
    assert 0 <= select_standing_frame(clip) < 20
    clip['q'][:, 0] = torch.arange(20.)
    with pytest.raises(ValueError, match='supported upright'):
        select_standing_frame(clip)


def test_world_pack_restores_xyz_full_rotation_and_joint_values():
    yaw = heading_matrix(torch.tensor([-math.pi/2]))
    root = torch.tensor([[[1., 2., .1, 1., 0.]]])
    q = torch.arange(27.).reshape(1, 1, 27)
    rotation = torch.eye(3).reshape(1, 1, 3, 3)
    frames = world_frames(root, q, rotation, torch.tensor([[3., 4., .6]]), yaw)
    assert isinstance(frames, MotionFrames)
    torch.testing.assert_close(frames.root[0], torch.tensor([-6., 4., .7, 0., 1.]), atol=1e-6, rtol=0)
    torch.testing.assert_close(frames.body[:, 1:28], q[0])
    torch.testing.assert_close(frames.body[:, -6:], matrix_to_6d(yaw.transpose(-1, -2)))


@pytest.mark.parametrize('spawn,expected', [(None, [8., 9., 2.7, 0., 1.]),
                                          ([2., 3., 0.], [2., 3., 2.7, 1., 0.])])
def test_initial_standing_transplants_idle_to_scene_support(config, skeleton, monkeypatch, spawn, expected):
    from md_pmg import evaluation, body_observation
    config.decoder_representation = 'joint_local_v2'
    saved = dict(stage='body', root_step=100000, step=40000)
    monkeypatch.setattr(evaluation, 'load_model', lambda *a: (None, None, config, saved))
    observer = SimpleNamespace(device=torch.device('cpu'), scanner=SimpleNamespace(
        support_query=lambda p, ids: (torch.full(p.shape[:-1], 2.), None)))
    monkeypatch.setattr(body_observation, 'BodyObservation', lambda *a, **kw: observer)
    idle, scene = idle_clip(), idle_clip()
    scene['position'][0, 0] = torch.tensor([8., 9., 99.])
    scene['rotation'][0, 0] = heading_matrix(torch.tensor(math.pi/2))
    # Poison every future reference; only the scene's first XY/heading may seed spawn.
    scene['position'][1:] = float('nan')
    scene['rotation'][1:] = float('nan')
    monkeypatch.setattr(torch, 'load', lambda path, **kw: {'idle': idle, 'scene': scene}[path])
    opts = dict(checkpoint='body', urdf=skeleton.urdf, device='cpu',
                idle_clip='idle', scene_clip='scene')
    if spawn is not None:
        opts['spawn'] = spawn
    gen = SmartGenerator(opts)
    assert gen.step == 40000
    motion = gen.initial_motion()
    assert len(motion) == 8
    torch.testing.assert_close(motion.root, torch.tensor(expected).repeat(8, 1), atol=1e-6, rtol=0)
    torch.testing.assert_close(motion.body[:, 1:28], torch.zeros(8, 27))
    torch.testing.assert_close(motion.body[:, 0], torch.full((8,), 2.7))
    rotation = torch.tensor([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]]) if spawn is None else torch.eye(3)
    torch.testing.assert_close(motion.body[:, -6:], matrix_to_6d(rotation).repeat(8, 1), atol=1e-6, rtol=0)
    motion.root.zero_()
    assert gen.initial_motion().root[0, 2] > 2  # Caller cannot corrupt seed history.


@pytest.mark.parametrize('history,maximum', [(8, 96), (16, 96), (32, 92)])
def test_frame_bounds_before_any_model_load(history, maximum):
    gen = SmartGenerator.__new__(SmartGenerator)
    gen.min_frames, gen.max_frames = 28, maximum
    for value in [0, 27, 29, maximum+4, 52.5]:
        with pytest.raises(ValueError, match='frames'):
            gen._validate_frames(value)
    assert gen._validate_frames(maximum) == maximum


@pytest.mark.parametrize('command', [Command(forward=1), Command(style='idle'),
                                     Command(heading=math.pi/2, style='idle')])
def test_generate_keeps_only_current_and_generated_future(config, skeleton, command):
    from md_pmg.features import MotionStatistics
    from md_pmg.tokenizer import Tokenizer
    config.decoder_representation = 'joint_local_v2'
    stats = MotionStatistics(config)
    gen = SmartGenerator.__new__(SmartGenerator)
    gen.device, gen.skeleton, gen.stats = torch.device('cpu'), skeleton, stats
    gen.history_frames, gen.frames = 8, 28
    gen.min_frames, gen.max_frames, gen.fps, gen.clearance, gen.sample_steps = 28, 96, 25, .7, 4
    tokenizer = Tokenizer(config).eval()
    def generate(request, steps):
        assert request.history_root.shape == (1, 8, 5)
        assert request.known.sum() == 20 and not request.known[..., 5:].any()
        root = torch.zeros(1, 28, 5)
        root[..., 0] = torch.arange(1, 29)/25
        root[..., 3] = 1
        decoded = torch.zeros(1, 28, 37)
        decoded[..., 27:33] = matrix_to_6d(torch.eye(3))
        return stats.root.normalize(root), None, decoded
    gen.model = SimpleNamespace(tokenizer=tokenizer, generate=generate)
    def rescan(prefix, state, capture_time, cached_next, history, augment):
        assert prefix['q'].shape[1] == 8 and capture_time.item() == 5
        assert history == 0 and not augment
        return cached_next
    gen.observer = SimpleNamespace(rescan=rescan, scanner=SimpleNamespace(
        support_query=lambda p, ids: (torch.zeros(p.shape[:-1]), torch.zeros(p.shape[:-1], dtype=torch.long))))
    root = torch.tensor([3., 4., .7, 1., 0.]).repeat(8, 1)
    root[:, 0] = torch.arange(8.) + 3
    body = torch.zeros(8, 34)
    body[:, 0], body[:, -6:] = .7, matrix_to_6d(torch.eye(3))
    context = MotionFrames(root, body)
    result = gen.generate(context, command, frames=28)
    assert isinstance(result.frames, MotionFrames) and len(result.frames) == 29
    torch.testing.assert_close(result.frames.root[0], root[-1])
    torch.testing.assert_close(result.root_path[-1], torch.tensor([4.12, 4., .7]))
    assert result.root_path.shape == (28, 3) and result.target_path.shape == (4, 3)
    assert result.scan_points is None and result.metrics['generation_s'] >= 0
    if command.style == 'idle':
        torch.testing.assert_close(result.target_path[:, :2], torch.tensor([10., 4.]).repeat(4, 1))
