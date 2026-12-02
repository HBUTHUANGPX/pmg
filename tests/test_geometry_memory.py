import torch

from md_pmg.geometry import SceneGeometry


def _legacy_distance(store, points, scene_ids):
    """The pre-optimization implementation, retained only for differential tests."""
    plane = store.planes.index_select(0, scene_ids)
    valid = store.plane_valid.index_select(0, scene_ids)
    pieces = store.piece_valid.index_select(0, scene_ids)
    floor = store.floor.index_select(0, scene_ids)
    flat = points.flatten(1, -2)
    distances = []
    chunk = max(256, min(32768, 16777216 //
                         (plane.shape[0]*plane.shape[1]*plane.shape[2])))
    for query in flat.split(chunk, 1):
        d = torch.einsum("bpc,bkfc->bpkf", query, plane[..., :3]) + plane[:, None, ..., 3]
        d = d.masked_fill(~valid[:, None], -torch.inf).amax(-1)
        d = d.masked_fill(~pieces[:, None], torch.inf).amin(-1)
        distances.append(torch.minimum(d, query[..., 2]-floor[:, None]))
    return torch.cat(distances, 1).reshape(points.shape[:-1])


def _collect_saved_bytes(function):
    total = 0
    seen = set()

    def pack(tensor):
        nonlocal total
        storage = tensor.untyped_storage()
        key = (storage.data_ptr(), tensor.storage_offset(), tensor.numel(), tensor.element_size())
        if key not in seen:
            seen.add(key)
            total += tensor.numel()*tensor.element_size()
        return tensor

    with torch.autograd.graph.saved_tensors_hooks(pack, lambda tensor: tensor):
        value = function()
    return value, total


def test_forward_is_exact_with_padded_planes_and_multiple_scenes():
    scene_a = torch.tensor([
        [1., 0., 0., -.5], [-1., 0., 0., -.7], [0., 1., 0., -1.],
        [0., -1., 0., 0.], [0., 0., 1., -.4], [0., 0., -1., -.6],
    ])
    scene_b = torch.tensor([
        [1., 0., 0., -.8], [0., 1., 0., -.9], [0., 0., 1., -1.],
    ])
    store = SceneGeometry([
        dict(planes=[scene_a], floor=-.2, excluded=1),
        dict(planes=[scene_b], floor=.1, excluded=0),
    ])
    points = torch.tensor([
        [[[-.2, .4, .1], [.8, .2, -.5], [.3, .9, .6], [0., .1, 0.]]],
        [[[.1, .3, .2], [-.7, .8, .4], [.9, -.1, .5], [.2, .6, -.8]]],
    ])
    scene_ids = torch.tensor([0, 1])
    actual = store.distance(points, scene_ids)
    expected = _legacy_distance(store, points, scene_ids)
    assert torch.equal(actual, expected)


def test_gradient_matches_legacy_and_finite_difference_away_from_ties():
    planes = torch.tensor([
        [1., 0., 0., -.5], [-1., 0., 0., -.5],
        [0., 1., 0., -1.], [0., -1., 0., 0.],
        [0., 0., 1., -.5], [0., 0., -1., -.5],
    ])
    store = SceneGeometry([dict(planes=[planes], floor=-1., excluded=0)])
    point = torch.tensor([[[[-.2, .8, 0.]]]], requires_grad=True)
    scene_ids = torch.tensor([0])

    distance = store.distance(point, scene_ids)
    gradient = torch.autograd.grad(distance.sum(), point)[0]
    legacy_point = point.detach().clone().requires_grad_(True)
    legacy_gradient = torch.autograd.grad(
        _legacy_distance(store, legacy_point, scene_ids).sum(), legacy_point)[0]
    torch.testing.assert_close(gradient, legacy_gradient, atol=0, rtol=0)

    epsilon = 1e-3
    numeric = torch.zeros_like(point)
    for index in range(3):
        plus, minus = point.detach().clone(), point.detach().clone()
        plus[..., index] += epsilon
        minus[..., index] -= epsilon
        numeric[..., index] = (
            store.distance(plus, scene_ids)-store.distance(minus, scene_ids))/(2*epsilon)
    torch.testing.assert_close(gradient, numeric, atol=1e-5, rtol=1e-5)


def test_face_tie_selects_a_valid_subgradient():
    planes = torch.tensor([[1., 0., 0., 0.], [-1., 0., 0., 0.]])
    store = SceneGeometry([dict(planes=[planes], floor=-10., excluded=0)])
    point = torch.zeros(1, 1, 1, 3, requires_grad=True)
    distance = store.distance(point, torch.tensor([0]))
    gradient = torch.autograd.grad(distance.sum(), point)[0]

    candidates = torch.tensor([[1., 0., 0.], [-1., 0., 0.]])
    assert torch.any(torch.all(torch.isclose(gradient.reshape(3), candidates), dim=-1))
    # A selected max subgradient must support the convex max at the kink.
    for _ in range(32):
        displacement = torch.randn(3)*.1
        moved = point.detach() + displacement
        assert store.distance(moved, torch.tensor([0])) >= (
            distance.detach() + gradient.reshape(3).dot(displacement))


def test_floor_minimum_tie_keeps_averaged_gradient():
    planes = torch.tensor([[1., 0., 0., 0.]])
    store = SceneGeometry([dict(planes=[planes], floor=0., excluded=0)])
    point = torch.zeros(1, 1, 1, 3, requires_grad=True)
    distance = store.distance(point, torch.tensor([0]))
    gradient = torch.autograd.grad(distance.sum(), point)[0]
    torch.testing.assert_close(gradient.reshape(3), torch.tensor([.5, 0., .5]))


def test_piece_minimum_tie_selects_one_candidate():
    planes = [torch.tensor([[1., 0., 0., -1.]]),
              torch.tensor([[-1., 0., 0., -1.]])]
    store = SceneGeometry([dict(planes=planes, floor=-10., excluded=0)])
    point = torch.zeros(1, 1, 1, 3, requires_grad=True)
    distance = store.distance(point, torch.tensor([0]))
    gradient = torch.autograd.grad(distance.sum(), point)[0]
    candidates = torch.tensor([[1., 0., 0.], [-1., 0., 0.]])
    assert torch.any(torch.all(torch.isclose(gradient.reshape(3), candidates), dim=-1))
    assert not torch.allclose(gradient.reshape(3), torch.zeros(3))


def test_saved_autograd_payload_is_substantially_reduced():
    torch.manual_seed(23)
    planes = [torch.randn(32, 4) for _ in range(8)]
    store = SceneGeometry([dict(planes=planes, floor=-2., excluded=0)])
    points = torch.rand(1, 66000, 3)*2-1
    scene_ids = torch.tensor([0])

    legacy_points = points.clone().requires_grad_(True)
    legacy, legacy_bytes = _collect_saved_bytes(
        lambda: _legacy_distance(store, legacy_points, scene_ids))
    optimized_points = points.clone().requires_grad_(True)
    optimized, optimized_bytes = _collect_saved_bytes(
        lambda: store.distance(optimized_points, scene_ids))

    assert torch.equal(optimized, legacy)
    legacy.sum().backward()
    optimized.sum().backward()
    assert optimized_points.grad is not None
    assert optimized_bytes < legacy_bytes*.75, (legacy_bytes, optimized_bytes)
