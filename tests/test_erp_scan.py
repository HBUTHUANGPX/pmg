import math

import pytest
import torch
import trimesh

from md_mogen.erp_cache import camera_pattern, sensor_module

from md_pmg.erp_scan import ERPScanner


def _floor_triangles():
    return torch.tensor([
        [[-10., -10., 0.], [10., -10., 0.], [10., 10., 0.]],
        [[-10., -10., 0.], [10., 10., 0.], [-10., 10., 0.]],
    ])


def _wall_triangles(x=2.):
    return torch.tensor([
        [[x, -10., -10.], [x, 10., -10.], [x, 10., 10.]],
        [[x, -10., -10.], [x, 10., 10.], [x, -10., 10.]],
    ])


def _identity(batch):
    return torch.eye(3).expand(batch, 3, 3).clone()


def _scan(scanner, positions, rotations=None):
    batch = positions.shape[0]
    rotations = _identity(batch) if rotations is None else rotations
    return scanner.scan(
        positions,
        rotations,
        torch.zeros(batch, 1, 3),
        torch.eye(3).expand(batch, 1, 3, 3),
        0.,
    )


def _expected_depth(pixel, camera_z, *, wall_x=None):
    directions, fixed = camera_pattern(device="cpu")
    factors = sensor_module("erp_geometry").optical_z_factors(directions)
    direction = directions[pixel]
    ranges = (0. - camera_z) / direction[2]
    if wall_x is not None:
        ranges = min(ranges, wall_x / direction[0])
    valid = fixed[pixel] & (factors[pixel] > 0)
    optical_z = ranges * factors[pixel]
    return (torch.where(valid, optical_z.clamp(0, 8), 8.).item(), valid.item())


def test_floor_and_wall_match_analytic_optical_depth():
    scanner = ERPScanner([], device="cpu")
    camera = torch.tensor([[0., 0., 1.]])
    pixel = (19, 19)

    scanner.set_scene(torch.empty(0, 3, 3))
    floor = _scan(scanner, camera)
    expected, valid = _expected_depth(pixel, camera[0, 2].item())
    assert floor["depth"].shape == (1, 40, 40)
    assert floor["depth"].dtype == torch.float32
    assert floor["valid"].dtype == torch.bool
    assert floor["occluded"].dtype == torch.bool
    assert floor["depth"][0, pixel[0], pixel[1]].item() == pytest.approx(expected, abs=2e-6)
    assert floor["valid"][0, pixel[0], pixel[1]].item() == valid

    scanner.set_scene(_wall_triangles())
    wall = _scan(scanner, camera)
    expected, valid = _expected_depth(pixel, camera[0, 2].item(), wall_x=2.)
    assert wall["depth"][0, pixel[0], pixel[1]].item() == pytest.approx(expected, abs=2e-6)
    assert wall["valid"][0, pixel[0], pixel[1]].item() == valid


def test_batch_partition_is_invariant_and_scene_replacement_is_deterministic():
    scanner = ERPScanner([], device="cpu")
    scanner.set_scene(torch.cat((_floor_triangles(), _wall_triangles(3.))))
    positions = torch.tensor([[0., 0., 1.], [.4, -.2, 1.2], [-.3, .3, .8]])
    angles = torch.tensor([0., .35, -.2])
    c, s = angles.cos(), angles.sin()
    rotations = torch.zeros(3, 3, 3)
    rotations[:, 0, 0], rotations[:, 0, 1] = c, -s
    rotations[:, 1, 0], rotations[:, 1, 1] = s, c
    rotations[:, 2, 2] = 1.

    batched = _scan(scanner, positions, rotations)
    singles = [_scan(scanner, positions[i:i + 1], rotations[i:i + 1])
               for i in range(3)]
    for index, single in enumerate(singles):
        torch.testing.assert_close(
            batched["depth"][index:index + 1], single["depth"], atol=2e-6, rtol=0)
        assert torch.equal(batched["valid"][index:index + 1], single["valid"])
        assert torch.equal(batched["occluded"][index:index + 1], single["occluded"])
        torch.testing.assert_close(batched["camera_position"][index], positions[index])
        torch.testing.assert_close(batched["camera_rotation"][index], rotations[index])

    scanner.set_scene(_wall_triangles(2.))
    first = _scan(scanner, positions[:1], rotations[:1])
    second = _scan(scanner, positions[:1], rotations[:1])
    assert torch.equal(first["depth"], second["depth"])
    assert torch.equal(first["valid"], second["valid"])
    assert torch.equal(first["occluded"], second["occluded"])


def test_robot_box_self_occludes_floor_without_nans():
    scanner = ERPScanner([(0, trimesh.creation.box(extents=(1., 1., 1.)))],
                         device="cpu")
    scanner.set_scene(torch.empty(0, 3, 3))
    camera = torch.tensor([[0., 0., 1.]])
    result = scanner.scan(
        camera,
        torch.eye(3)[None],
        torch.tensor([[[2., 0., 0.]]]),
        torch.eye(3)[None, None],
        0.,
    )
    pixel = (19, 19)
    expected, valid = _expected_depth(pixel, camera[0, 2].item(), wall_x=1.5)
    assert result["depth"][0, pixel[0], pixel[1]].item() == pytest.approx(expected, abs=2e-6)
    assert result["valid"][0, pixel[0], pixel[1]].item() == valid
    for key in ("depth", "valid", "occluded", "camera_position", "camera_rotation"):
        assert not torch.isnan(result[key].float()).any(), key
    assert torch.isfinite(result["depth"]).all()
    assert ((result["depth"] == 8.) | result["valid"]).all()
    assert math.isfinite(result["depth"].sum().item())


def test_visual_link_index_need_not_equal_visual_slot():
    scanner = ERPScanner([(3, trimesh.creation.box(extents=(1., 1., 1.)))], device='cpu')
    p = torch.zeros(1, 4, 3)
    p[:, 3] = torch.tensor([2., 0., 0.])
    result = scanner.scan(torch.tensor([[0., 0., 1.]]), torch.eye(3)[None], p,
                          torch.eye(3).expand(1, 4, 3, 3), 0.)
    expected, _ = _expected_depth((19, 19), 1., wall_x=1.5)
    assert result['depth'][0, 19, 19].item() == pytest.approx(expected, abs=2e-6)


def test_near_terrain_hit_is_invalid_instead_of_seeing_floor_through_it():
    scanner = ERPScanner([], device='cpu')
    scanner.set_scene(_wall_triangles(.01))
    result = _scan(scanner, torch.tensor([[0., 0., 1.]]))
    assert not result['valid'][0, 19, 19]
    assert result['depth'][0, 19, 19] == 8.


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')
def test_cuda_stream_and_bvh_match_cpu_depth():
    from md_pmg.erp_camera import CameraMount
    outputs = []
    for device in ['cpu', 'cuda:0']:
        stream = torch.cuda.Stream() if device != 'cpu' else None
        from contextlib import nullcontext
        with torch.cuda.stream(stream) if stream is not None else nullcontext():
            scanner = ERPScanner([], device=device)
            scanner.set_scene(_wall_triangles())
            mount = CameraMount().to(device=device, dtype=torch.float32)
            p = torch.tensor([[0., 0., .7]], device=device)
            r = torch.eye(3, device=device)[None]
            cp, cr = mount(p, r)
            result = scanner.scan(cp, cr, p[:, None], r[:, None], 0.)
            outputs.append({k: result[k].cpu() for k in ['depth', 'valid', 'occluded']})
    torch.testing.assert_close(outputs[0]['depth'], outputs[1]['depth'], atol=3e-5, rtol=1e-5)
    assert torch.equal(outputs[0]['valid'], outputs[1]['valid'])
    assert torch.equal(outputs[0]['occluded'], outputs[1]['occluded'])
