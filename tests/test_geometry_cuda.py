import importlib.util
from pathlib import Path

import pytest
import torch

from md_pmg.geometry import SceneGeometry


def _benchmark_module():
    path = Path(__file__).resolve().parents[1] / "scripts/benchmark_geometry.py"
    spec = importlib.util.spec_from_file_location("benchmark_geometry", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_benchmark_reads_motion_and_augmented_scene_from_v2_sidecar(tmp_path):
    base = dict(position=torch.ones(8, 32, 3), scene=dict(floor=0.))
    torch.save(base, tmp_path/"base.pt")
    torch.save(dict(scene=dict(floor=.25)), tmp_path/"aug.pt")
    record = dict(id="base", path="base.pt", variants=[
        dict(id="base", path="base.pt"), dict(id="aug", path="aug.pt")])
    clip, scene, metadata = _benchmark_module()._load_real_query(record, tmp_path)
    assert torch.equal(clip["position"], base["position"])
    assert scene["floor"] == .25
    assert metadata == dict(clip_id="base", scene_id="aug", variant=1,
                            variant_count=2, augmented=True)


def test_benchmark_legacy_matches_torch_distance_and_gradient():
    store = SceneGeometry([dict(planes=[torch.randn(7, 4), torch.randn(3, 4)],
                                floor=-.2, excluded=0)])
    points = torch.randn(1, 3, 12, 3, requires_grad=True)
    ids = torch.tensor([0])
    expected = store.distance(points, ids)
    legacy = _benchmark_module()._legacy_distance(store, points, ids)
    torch.testing.assert_close(legacy, expected, atol=0, rtol=0)
    torch.testing.assert_close(torch.autograd.grad(legacy.sum(), points)[0],
                               torch.autograd.grad(expected.sum(), points)[0],
                               atol=0, rtol=0)


def _value_and_gradient(store, points, scene_ids):
    tracked = points.detach().clone().requires_grad_(True)
    value = store.distance(tracked, scene_ids)
    gradient = torch.autograd.grad(value.sum(), tracked)[0]
    return value.detach(), gradient.detach()


def _assert_matches_cpu(scenes, points, scene_ids, *, atol=2e-6, rtol=2e-6):
    cpu_store = SceneGeometry(scenes)
    gpu_store = SceneGeometry(scenes).cuda()
    expected, expected_gradient = _value_and_gradient(
        cpu_store, points.cpu(), scene_ids.cpu())
    actual, actual_gradient = _value_and_gradient(
        gpu_store, points.cuda(), scene_ids.cuda())
    torch.testing.assert_close(actual.cpu(), expected, atol=atol, rtol=rtol)
    torch.testing.assert_close(
        actual_gradient.cpu(), expected_gradient, atol=atol, rtol=rtol)


def test_scene_geometry_packs_only_real_faces():
    a, b = torch.randn(6, 4), torch.randn(9, 4)
    store = SceneGeometry([
        dict(planes=[], floor=0., excluded=0),
        dict(planes=[a, b], floor=-1., excluded=0),
    ])
    assert torch.equal(store.packed_planes, torch.cat((a, b)))
    assert store.piece_offsets.tolist() == [0, 6, 15]
    assert store.scene_offsets.tolist() == [0, 0, 2]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_cuda_heterogeneous_arbitrary_plane_counts_match_cpu():
    generator = torch.Generator().manual_seed(91)
    plane_pieces = [
        [torch.randn(2, 4, generator=generator)],
        [torch.randn(5, 4, generator=generator),
         torch.randn(1, 4, generator=generator)],
        [torch.randn(9, 4, generator=generator),
         torch.randn(4, 4, generator=generator),
         torch.randn(7, 4, generator=generator)],
    ]
    scenes = [
        dict(planes=plane_pieces[0], floor=-.4, excluded=0),
        dict(planes=plane_pieces[1], floor=.2, excluded=0),
        dict(planes=plane_pieces[2], floor=-.1, excluded=0),
    ]
    points = torch.randn(3, 3, 11, 3, generator=generator)
    # Non-contiguous indices exercise explicit host-to-kernel batching.
    scene_ids = torch.tensor([2, 0, 1, 2, 1, 0])[::2]
    assert not scene_ids.is_contiguous()
    _assert_matches_cpu(scenes, points, scene_ids, atol=4e-6, rtol=4e-6)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_cuda_floor_only_scenes_and_padding_match_cpu():
    scenes = [
        dict(planes=[], floor=.35, excluded=0),
        dict(planes=[], floor=-.8, excluded=0),
        dict(planes=[], floor=.05, excluded=0),
    ]
    generator = torch.Generator().manual_seed(17)
    points = torch.randn(3, 2, 13, 3, generator=generator)
    scene_ids = torch.tensor([0, 2, 1])
    _assert_matches_cpu(scenes, points, scene_ids)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_cuda_random_exact_ties_keep_reference_value_and_valid_gradient():
    generator = torch.Generator().manual_seed(20261020)
    origin = torch.randn(3, generator=generator)
    face_normals = torch.randint(-4, 5, (11, 3), generator=generator).float()
    face_planes = torch.cat((face_normals, -(face_normals @ origin)[:, None]), -1)
    other_normals = torch.randint(-3, 4, (7, 3), generator=generator).float()
    other_planes = torch.cat((other_normals, -(other_normals @ origin)[:, None]), -1)
    floor = origin[2].item()  # Ties the floor to the piece minimum at origin.
    scenes = [
        dict(planes=[face_planes, other_planes], floor=floor, excluded=0),
        dict(planes=[face_planes], floor=-10., excluded=0),
    ]
    points = torch.randn(2, 2, 9, 3, generator=generator)
    points[0, 0, 0] = origin
    points[1, 1, 4] = origin
    scene_ids = torch.tensor([0, 1])

    cpu_store, gpu_store = SceneGeometry(scenes), SceneGeometry(scenes).cuda()
    expected, _ = _value_and_gradient(cpu_store, points, scene_ids)
    actual, actual_gradient = _value_and_gradient(
        gpu_store, points.cuda(), scene_ids.cuda())
    torch.testing.assert_close(actual.cpu(), expected, atol=4e-6, rtol=4e-6)
    # Cross-device dot reduction can move an exact tie by an ulp. Accept any
    # branch selected by that near-tie, including the floor's averaged branch.
    floor_normal = torch.tensor([0., 0., 1.])
    candidates = torch.cat((face_normals, other_normals, floor_normal[None]))
    candidates = torch.cat((candidates, .5*(candidates+floor_normal)))
    gradients = actual_gradient.cpu().reshape(-1, 1, 3)
    valid = torch.isclose(
        gradients, candidates[None], atol=4e-6, rtol=4e-6).all(-1).any(-1)
    assert valid.all(), actual_gradient


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_cuda_exact_floor_tie_averages_piece_and_floor_gradients():
    scenes = [dict(
        planes=[torch.tensor([[1., 0., 0., 0.]])],
        floor=0., excluded=0)]
    points = torch.tensor([[[[0., 0., 0.], [0., 1., 0.]]]])
    expected, expected_gradient = _value_and_gradient(
        SceneGeometry(scenes), points, torch.tensor([0]))
    actual, actual_gradient = _value_and_gradient(
        SceneGeometry(scenes).cuda(), points.cuda(), torch.tensor([0]).cuda())
    torch.testing.assert_close(actual.cpu(), expected)
    torch.testing.assert_close(actual_gradient.cpu(), expected_gradient)
    torch.testing.assert_close(
        actual_gradient.cpu()[0, 0, 0], torch.tensor([.5, 0., .5]))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_cuda_autocast_and_noncontiguous_points_match_fp32_cpu_reference():
    planes = torch.tensor([
        [.3, .4, .5, -.45], [-.2, .5, .6, -.35],
        [.7, -.1, .2, -.5], [-.4, .2, -.8, -.3],
    ])
    scenes = [dict(planes=[planes], floor=-.2, excluded=0)]
    generator = torch.Generator().manual_seed(33)
    storage = torch.randn(2, 13, 2, 3, generator=generator)
    points = storage.transpose(1, 2)
    assert not points.is_contiguous()
    scene_ids = torch.tensor([0, 0])

    # Autocast receives the already rounded FP16 input. The CPU reference must
    # see those exact values (promoted to FP32 for Torch's CPU einsum), not the
    # unrounded source points.
    rounded_points = points.half()
    cpu_store = SceneGeometry(scenes)
    expected, expected_gradient = _value_and_gradient(
        cpu_store, rounded_points.float(), scene_ids)
    gpu_store = SceneGeometry(scenes).cuda()
    assert gpu_store.planes.dtype == torch.float32
    assert gpu_store.packed_planes.dtype == torch.float32
    assert gpu_store.floor.dtype == torch.float32
    gpu_points = rounded_points.cuda().requires_grad_(True)
    assert gpu_points.dtype == torch.float16
    assert not gpu_points.is_contiguous()
    with torch.autocast("cuda", dtype=torch.float16):
        actual = gpu_store.distance(gpu_points, scene_ids.cuda())
    actual.sum().backward()
    assert actual.dtype == torch.float32
    torch.testing.assert_close(actual.cpu(), expected, atol=4e-6, rtol=4e-6)
    assert gpu_points.grad.dtype == torch.float16
    torch.testing.assert_close(
        gpu_points.grad.cpu(), expected_gradient.half(),
        atol=2e-3, rtol=2e-3)
