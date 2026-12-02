import torch
from md_pmg.features import (build_features, forward_difference, root_conditions,
                            matrix_to_6d, rotation_6d_to_matrix)
from md_pmg.losses import root_dynamics, motion_auxiliary, decode_geometry, mean_valid, mean_per_sample
from md_pmg.geometry import SceneGeometry, support_query
from md_pmg.data import features, training_request


def test_horizontal_position_values_and_gradient():
    from md_pmg.features import horizontal_position
    position = torch.randn(2, 8, 3, requires_grad=True)
    original = position.detach().clone()
    result = horizontal_position(position)
    expected = position * position.new_tensor((1, 1, 0))
    torch.testing.assert_close(result, expected, atol=0, rtol=0)
    result.sum().backward()
    torch.testing.assert_close(position.grad, torch.tensor((1., 1., 0.)).expand_as(position))
    torch.testing.assert_close(position.detach(), original, atol=0, rtol=0)


def test_urdf_roundtrip(skeleton):
    q = skeleton.limits[:, 0] + torch.rand(4, 10, 27)*(skeleton.limits[:, 1]-skeleton.limits[:, 0])
    p = torch.randn(4, 10, 3)
    r = torch.eye(3).expand(4, 10, 3, 3)
    position, rotation = skeleton(q, p, r)
    network_p, network_r = skeleton.to_network(position, rotation)
    recovered_p, recovered_r = skeleton.to_robot(network_p, network_r)
    torch.testing.assert_close(position, recovered_p)
    torch.testing.assert_close(rotation, recovered_r)
    projected, degenerate = skeleton.project_joints(network_r)
    assert not degenerate.any()
    torch.testing.assert_close(projected, q, atol=5e-7, rtol=1e-5)
    free = skeleton.free_positions(network_p[..., 0, :], network_r)
    torch.testing.assert_close(free, network_p)


def test_degenerate_hinge_holds_previous_frame(skeleton):
    q = torch.full((2, 4, 27), .2)
    _, r = skeleton(q, torch.zeros(2, 4, 3), torch.eye(3).expand(2, 4, 3, 3))
    # Zero local rotation is a malformed example with C=S=0.
    r[:, 0, 9] = 0
    r[:, 2:, 9] = 0
    previous = torch.full((2, 27), .1)
    result, invalid = skeleton.project_joints(r, previous)
    assert invalid[:, 0, 8].all() and invalid[:, 2:, 8].all()
    torch.testing.assert_close(result[:, :, 8], torch.tensor([[.1, .2, .2, .2]]).expand(2, 4))


def test_features_and_contacts(skeleton):
    q = torch.zeros(2, 16, 27)
    p = torch.zeros(2, 16, 3)
    p[..., 2] = .68
    position, rotation = skeleton.from_raw(q, p, torch.tensor([1., 0., 0., 0.]).expand(2, 16, 4))
    height = position[..., 28:, 2].clone()
    support = torch.zeros(2, 16, 4, dtype=torch.long)
    root, body = build_features(position, rotation, height, support)
    assert root.shape == (2, 16, 5) and body.shape == (2, 16, 385)
    assert body[..., -4:].all()
    raised = height + .031
    assert not build_features(position, rotation, raised, support)[1][..., -4:].any()
    moving = position.clone()
    moving[..., 0] += torch.arange(16)[None, :, None] * .003
    assert not build_features(moving, rotation, height, support)[1][..., -4:].any()
    torch.testing.assert_close(rotation_6d_to_matrix(matrix_to_6d(rotation)), rotation)
    fk, _, _ = decode_geometry(root, body, skeleton)
    torch.testing.assert_close(fk, position)


def test_valid_difference_boundary():
    x = torch.tensor([[[0.], [1.], [3.], [999.], [999.]]])
    v = forward_difference(x, fps=1, lengths=torch.tensor([3]))
    torch.testing.assert_close(v[0, :, 0], torch.tensor([1., 2., 2., 2., 2.]))


def test_root_dynamic_matches_true_acceleration():
    t = torch.arange(14)/25
    root = torch.zeros(1, 14, 5)
    root[0, :, 0] = t.square()
    root[0, :, 1] = .6
    root[0, :, 3], root[0, :, 4] = (t*t).cos(), (t*t).sin()
    valid = torch.ones(1, 12, dtype=torch.bool)
    velocity, accel = root_dynamics(root[:, 2:], root[:, 2:], root[:, :2], valid, 25)
    assert velocity == 0 and accel == 0
    predicted = root[:, 2:].clone()
    predicted[:, 0, 0] += .1
    velocity, accel = root_dynamics(predicted, root[:, 2:], root[:, :2], valid, 25)
    assert velocity > 0 and accel > 0


def test_masked_mean_values_and_gradients():
    value = torch.randn(3, 7, 32, 3, requires_grad=True)
    valid = torch.rand(3, 7) > .3
    actual = mean_valid(value, valid)
    selected = value[valid].mean()
    torch.testing.assert_close(actual, selected)
    first = torch.autograd.grad(actual, value, retain_graph=True)[0]
    second = torch.autograd.grad(selected, value)[0]
    torch.testing.assert_close(first, second)
    assert mean_valid(value, torch.zeros_like(valid)) == 0


def test_sparse_loss_is_invariant_to_unequal_microbatches():
    value = torch.randn(9, 7, 390, requires_grad=True)
    mask = torch.rand_like(value) > .5
    mask[:2] = False
    mask[2:5, :, :300] = False
    whole = mean_per_sample(value.square(), mask)
    split = sum(mean_per_sample(value[a:b].square(), mask[a:b])*(b-a)/9
                for a, b in ((0, 4), (4, 5), (5, 9)))
    torch.testing.assert_close(whole, split)
    ga = torch.autograd.grad(whole, value, retain_graph=True)[0]
    gb = torch.autograd.grad(split, value)[0]
    torch.testing.assert_close(ga, gb)


def test_sliding_not_disabled_by_predicted_contacts():
    body = torch.zeros(1, 12, 385)
    target = body.clone()
    target[..., -4:] = 1
    fk = torch.zeros(1, 12, 32, 3)
    fk[..., 0] = torch.arange(12)[None, :, None]*.01
    support = torch.zeros(1, 12, 4, dtype=torch.long)
    valid = torch.ones(1, 12, dtype=torch.bool)
    _, slide = motion_auxiliary(fk, body, target, support, valid, 25)
    torch.testing.assert_close(slide, torch.tensor(.25))
    body[..., -4:] = 1
    _, other = motion_auxiliary(fk, body, target, support, valid, 25)
    torch.testing.assert_close(slide, other)


def test_geometry_interior_and_gradient():
    planes = torch.tensor([[1., 0., 0., -.5], [-1., 0., 0., -.5],
                           [0., 1., 0., -.5], [0., -1., 0., -.5],
                           [0., 0., 1., -1.], [0., 0., -1., 0.]])
    store = SceneGeometry([dict(planes=[planes], floor=0., excluded=0)])
    point = torch.tensor([[[[0., 0., .8], [2., 0., .8], [2., 0., -.1]]]], requires_grad=True)
    distance = store.distance(point, torch.tensor([0]))
    torch.testing.assert_close(distance, torch.tensor([[[-.2, .8, -.1]]]))
    (-distance).clamp_min(0).sum().backward()
    assert point.grad[0, 0, 0, 2] < 0  # gradient descent pushes near-top interior upward


def test_no_future_leakage(skeleton, model, config):
    n, t, h = 2, 24, 8
    q = torch.randn(n, t, 27)*.05
    p = torch.zeros(n, t, 3)
    p[..., 2] = .65
    pos, rot = skeleton.from_raw(q, p, torch.tensor([1., 0., 0., 0.]).expand(n, t, 4))
    sample = dict(q=q, position=pos, rotation=rot, support_height=torch.zeros(n, t, 4),
                  support_id=torch.zeros(n, t, 4, dtype=torch.long), erp=torch.zeros(n, 2, 40, 40),
                  origin=torch.zeros(n, 3), yaw=torch.eye(3).expand(n, 3, 3), scene_id=torch.zeros(n, dtype=torch.long))
    first, _ = training_request(sample, h, 12, model.tokenizer, model.stats, config, spatial_drop=1.)
    sample["position"][:, h:] += 10
    second, _ = training_request(sample, h, 12, model.tokenizer, model.stats, config, spatial_drop=1.)
    torch.testing.assert_close(first.history_latent, second.history_latent, atol=0, rtol=0)
    root1 = model.root(first, model.root.terrain(first.erp))
    root2 = model.root(second, model.root.terrain(second.erp))
    torch.testing.assert_close(root1, root2, atol=0, rtol=0)
