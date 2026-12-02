from contextlib import nullcontext

import pytest
import torch
import warp

from md_mogen.erp_cache import camera_pattern, sensor_module
from md_pmg.skeleton import Skeleton
from conftest import URDF as MAIN_URDF


def _floor_triangles(floor=0.):
    return torch.tensor([
        [[-10., -10., floor], [10., -10., floor], [10., 10., floor]],
        [[-10., -10., floor], [10., 10., floor], [-10., 10., floor]],
    ])


def _wall_triangles(x):
    return torch.tensor([
        [[x, -10., -10.], [x, 10., -10.], [x, 10., 10.]],
        [[x, -10., -10.], [x, 10., 10.], [x, -10., 10.]],
    ])


def _scene(x, floor=0., owner=1):
    floor_triangles = _floor_triangles(floor)
    wall_triangles = _wall_triangles(x)
    triangles = torch.cat((floor_triangles, wall_triangles))
    owners = torch.cat((
        torch.ones(len(floor_triangles), dtype=torch.long),
        torch.full((len(wall_triangles),), owner, dtype=torch.long),
    ))
    return dict(triangles=triangles, triangle_owners=owners, floor=floor)


def _identity(batch):
    return torch.eye(3).expand(batch, 3, 3).clone()


def _analytic_depth(pixel, camera_z, wall_x):
    directions, fixed = camera_pattern(device="cpu")
    factors = sensor_module("erp_geometry").optical_z_factors(directions)
    direction = directions[pixel]
    floor_range = (0. - camera_z) / direction[2]
    wall_range = wall_x / direction[0]
    optical_z = min(floor_range, wall_range) * factors[pixel]
    valid = fixed[pixel] & (factors[pixel] > 0)
    return (torch.where(valid, optical_z.clamp(0, 8), 8.).item(), valid.item())


def test_batched_scene_ids_select_distinct_geometry_in_one_batch():
    from md_pmg.body_observation import BatchedERPScanner
    from md_pmg.erp_scan import ERPScanner

    walls = (2., 4.)
    scanner = BatchedERPScanner([], [_scene(wall) for wall in walls], device="cpu")
    camera = torch.tensor([[0., 0., 1.], [0., 0., 1.]])
    scene_ids = torch.tensor([0, 1], dtype=torch.long)
    result = scanner.scan(
        camera,
        _identity(2),
        torch.zeros(2, 1, 3),
        torch.eye(3).expand(2, 1, 3, 3),
        scene_ids,
    )

    singles = []
    for wall in walls:
        single = ERPScanner([], device="cpu")
        single.set_scene(_scene(wall)["triangles"])
        singles.append(single.scan(
            camera[:1],
            _identity(1),
            torch.zeros(1, 1, 3),
            torch.eye(3)[None, None],
            0.,
        ))

    for index, wall in enumerate(walls):
        expected, valid = _analytic_depth((19, 19), 1., wall)
        assert result["depth"][index, 19, 19].item() == pytest.approx(expected, abs=2e-6)
        assert bool(result["valid"][index, 19, 19]) == valid
        torch.testing.assert_close(
            result["depth"][index:index + 1], singles[index]["depth"],
            atol=2e-6, rtol=0)
        assert torch.equal(
            result["valid"][index:index + 1], singles[index]["valid"])
        assert torch.equal(
            result["occluded"][index:index + 1], singles[index]["occluded"])

    assert not torch.equal(
        result["depth"][0, 19, 19], result["depth"][1, 19, 19])


def test_support_query_uses_highest_surface_and_scene_local_owner_ids():
    from md_pmg.body_observation import BatchedERPScanner

    high = torch.tensor([[[-1., -1., .8], [1., -1., .8], [0., 1., .8]]])
    low = torch.tensor([[[-1., -1., .25], [1., -1., .25], [0., 1., .25]]])
    floor_only = torch.empty(0, 3, 3)
    scanner = BatchedERPScanner([], [
        dict(triangles=high, triangle_owners=torch.tensor([11]), floor=-.2),
        dict(triangles=low, triangle_owners=torch.tensor([7]), floor=.05),
        dict(triangles=floor_only, triangle_owners=torch.empty(0, dtype=torch.long),
             floor=.3),
    ], device="cpu")
    points = torch.tensor([
        [[.2, .1, 2.], [3., 3., 2.]],
        [[.2, .1, 2.], [3., 3., 2.]],
        [[.2, .1, 2.], [3., 3., 2.]],
    ])
    heights, owners = scanner.support_query(points, torch.tensor([0, 1, 2]))

    torch.testing.assert_close(
        heights, torch.tensor([[.8, -.2], [.25, .05], [.3, .3]]),
        atol=2e-6, rtol=0)
    assert torch.equal(owners, torch.tensor([[11, 0], [7, 0], [0, 0]]))
    assert heights.shape == points.shape[:-1]
    assert owners.shape == points.shape[:-1]


def test_batched_robot_self_occlusion_matches_single_scanner():
    import trimesh

    from md_pmg.body_observation import BatchedERPScanner
    from md_pmg.erp_scan import ERPScanner

    scenes = [dict(
        triangles=torch.empty(0, 3, 3),
        triangle_owners=torch.empty(0, dtype=torch.long),
        floor=0.,
    )]
    visual = (3, trimesh.creation.box(extents=(1., 1., 1.)))
    camera = torch.tensor([[0., 0., 1.]])
    link_position = torch.zeros(1, 4, 3)
    link_position[:, 3] = torch.tensor([2., 0., 0.])
    link_rotation = torch.eye(3).expand(1, 4, 3, 3)
    batched = BatchedERPScanner([visual], scenes, device="cpu").scan(
        camera, _identity(1), link_position, link_rotation,
        torch.tensor([0], dtype=torch.long))

    single = ERPScanner([visual], device="cpu")
    single.set_scene(torch.empty(0, 3, 3))
    expected = single.scan(
        camera, _identity(1), link_position, link_rotation, 0.)
    for key in ("depth", "valid", "occluded"):
        assert torch.equal(batched[key], expected[key]), key
    expected_depth, _ = _analytic_depth((19, 19), 1., 1.5)
    assert batched["depth"][0, 19, 19].item() == pytest.approx(
        expected_depth, abs=2e-6)


def test_body_support_uses_world_transform_and_local_window_height(monkeypatch):
    from md_pmg import body_observation

    monkeypatch.setattr(body_observation, "robot_visuals", lambda *_: ([], []))
    skeleton = Skeleton(MAIN_URDF)
    platform = torch.tensor([[[19., -11., .4], [21., -11., .4], [20., -10., .4]]])
    scene = dict(
        triangles=platform,
        triangle_owners=torch.tensor([23], dtype=torch.long),
        floor=0.,
    )
    handler = body_observation.BodyObservation(
        [scene], skeleton, skeleton.urdf, device="cpu")

    assert handler.mount.metadata()["optical_axis_total_pitch_down_deg"] == 49.
    prefix = dict(
        q=torch.zeros(1, 2, 27),
        position=torch.zeros(1, 2, 32, 3),
        rotation=torch.eye(3).expand(1, 2, 32, 3, 3).clone(),
    )
    prefix["position"][..., -4:, :] = torch.tensor([.5, 0., 0.])
    yaw = torch.tensor([[[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]]])
    state = dict(
        origin=torch.tensor([[10., 20., 1.]]),
        yaw=yaw,
        scene_id=torch.tensor([0], dtype=torch.long),
    )
    height, owner = handler.support(prefix, state)

    assert height.shape == (1, 2, 4)
    assert owner.shape == (1, 2, 4)
    torch.testing.assert_close(height, torch.full((1, 2, 4), -.6), atol=2e-6, rtol=0)
    assert torch.equal(owner, torch.full((1, 2, 4), 23, dtype=torch.long))


def test_rescan_preserves_seed_capture_and_rescans_generated_poses(monkeypatch):
    from md_pmg import body_observation

    monkeypatch.setattr(body_observation, "robot_visuals", lambda *_: ([], []))
    skeleton = Skeleton(MAIN_URDF)
    scene = _scene(2.)
    handler = body_observation.BodyObservation(
        [scene], skeleton, skeleton.urdf, device="cpu")

    frames, history = 4, 2
    one_root = torch.tensor([[
        [0., 0., 0.], [0., 0., 0.], [.6, 0., 0.], [1.2, 0., 0.],
    ]])
    root_x = one_root.expand(3, -1, -1).clone()
    angles = torch.tensor([0., 0., .4, 1.]).expand(3, -1)
    cosine, sine = angles.cos(), angles.sin()
    root_rotation = torch.zeros(3, frames, 3, 3)
    root_rotation[:, :, 0, 0], root_rotation[:, :, 0, 1] = cosine, -sine
    root_rotation[:, :, 1, 0], root_rotation[:, :, 1, 1] = sine, cosine
    root_rotation[:, :, 2, 2] = 1.
    q = torch.zeros(3, frames, 27)
    q[:, 2, 7], q[:, 3, 7] = .2, -.2
    local_position, local_rotation = skeleton(
        q, root_x, root_rotation)
    prefix = dict(q=q, position=local_position, rotation=local_rotation)
    state = dict(
        origin=torch.zeros(3, 3),
        yaw=_identity(3),
        scene_id=torch.zeros(3, dtype=torch.long),
    )
    cached = torch.full((3, 2, 40, 40), .123)
    capture_time = torch.tensor([1., 2., 2.5])
    actual = handler.rescan(
        prefix, state, capture_time, cached, history, augment=False)

    def direct(joint, root, rotation):
        local_position, local_rotation = skeleton(
            joint, root, rotation)
        camera_position, camera_rotation = handler.mount(
            local_position[:, handler.waist],
            local_rotation[:, handler.waist],
        )
        scan = handler.scanner.scan(
            camera_position, camera_rotation, local_position, local_rotation,
            torch.zeros(3, dtype=torch.long))
        from md_pmg.erp import prepare_erp
        return prepare_erp(scan["depth"], scan["valid"], augment=False)

    endpoint = direct(q[:, 2], root_x[:, 2], root_rotation[:, 2])
    midpoint_rotation = _identity(3)
    midpoint_angle = torch.tensor(.7)
    midpoint_cosine, midpoint_sine = midpoint_angle.cos(), midpoint_angle.sin()
    midpoint_rotation[:, 0, 0] = midpoint_cosine
    midpoint_rotation[:, 0, 1] = -midpoint_sine
    midpoint_rotation[:, 1, 0] = midpoint_sine
    midpoint_rotation[:, 1, 1] = midpoint_cosine
    midpoint = direct(
        .5*(q[:, 2]+q[:, 3]),
        .5*(root_x[:, 2]+root_x[:, 3]),
        midpoint_rotation,
    )
    assert actual.shape == cached.shape
    assert actual.dtype == torch.float32
    assert torch.equal(actual[0], cached[0])
    assert torch.isfinite(actual).all()
    torch.testing.assert_close(actual[1], endpoint[1], atol=2e-6, rtol=0)
    torch.testing.assert_close(actual[2], midpoint[1], atol=2e-6, rtol=0)
    assert actual[0, 1].all() and actual[1:, 1].any()
    assert not torch.equal(actual[1], cached[1])
    assert not torch.equal(actual[2], cached[2])
    assert not torch.equal(actual[1], actual[2])


def test_noisy_prefix_rescans_delayed_capture_inside_former_seed(monkeypatch):
    from md_pmg import body_observation
    monkeypatch.setattr(body_observation, "robot_visuals", lambda *_: ([], []))
    skeleton = Skeleton(MAIN_URDF)
    handler = body_observation.BodyObservation([_scene(2.)], skeleton, skeleton.urdf, device="cpu")
    frames = 12
    q = torch.zeros(2, frames, 27)
    root = torch.zeros(2, frames, 3)
    root[..., 2] = .91
    position, rotation = skeleton(q, root, torch.eye(3).expand(2, frames, 3, 3))
    prefix = dict(q=q, position=position, rotation=rotation)
    state = dict(origin=torch.zeros(2, 3), yaw=_identity(2),
                 scene_id=torch.zeros(2, dtype=torch.long))
    cached = torch.full((2, 2, 40, 40), .123)
    output = handler.rescan(prefix, state, torch.tensor([6.5, 6.5]), cached,
                            history=torch.tensor([8, 0]), augment=False)
    torch.testing.assert_close(output[0], cached[0], atol=0, rtol=0)
    assert not torch.equal(output[1], cached[1])
    assert output[1, 1].any()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_cuda_batched_scene_cast_matches_cpu_on_nondefault_stream():
    from md_pmg.body_observation import BatchedERPScanner

    scenes = [_scene(2.), _scene(4.)]
    outputs = []
    for device in ("cpu", "cuda:0"):
        stream = torch.cuda.Stream() if device != "cpu" else None
        context = torch.cuda.stream(stream) if stream is not None else nullcontext()
        with context:
            scanner = BatchedERPScanner([], scenes, device=device)
            camera = torch.tensor([[0., 0., 1.], [0., 0., 1.]], device=device)
            result = scanner.scan(
                camera,
                torch.eye(3, device=device).expand(2, 3, 3),
                torch.zeros(2, 1, 3, device=device),
                torch.eye(3, device=device).expand(2, 1, 3, 3),
                torch.tensor([0, 1], dtype=torch.long, device=device),
            )
            outputs.append({key: result[key].cpu() for key in
                            ("depth", "valid", "occluded")})
    torch.testing.assert_close(outputs[0]["depth"], outputs[1]["depth"],
                               atol=3e-5, rtol=1e-5)
    assert torch.equal(outputs[0]["valid"], outputs[1]["valid"])
    assert torch.equal(outputs[0]["occluded"], outputs[1]["occluded"])
