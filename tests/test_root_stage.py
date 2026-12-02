from dataclasses import replace

import torch

from md_pmg.config import ModelConfig, Network
from md_pmg.features import MotionStatistics
from md_pmg.tokenizer import Tokenizer


def local_config():
    return ModelConfig(decoder_representation="joint_local_v2",
                       tokenizer=Network(32, 2, 4, 64),
                       root=Network(32, 2, 4, 64), latent_dim=64)


def physical_sample(skeleton, frames=32, batch=2):
    q = torch.zeros(batch, frames, 27)
    p = torch.zeros(batch, frames, 3)
    p[..., 0] = torch.arange(frames)*.01
    p[..., 2] = .7
    position, rotation = skeleton.from_raw(
        q, p, torch.tensor([1., 0., 0., 0.]).expand(batch, frames, 4))
    return dict(q=q, position=position, rotation=rotation,
                support_height=torch.zeros(batch, frames, 4),
                support_id=torch.zeros(batch, frames, 4, dtype=torch.long),
                erp=torch.zeros(batch, 2, 40, 40),
                origin=torch.zeros(batch, 3), yaw=torch.eye(3).expand(batch, 3, 3),
                scene_id=torch.zeros(batch, dtype=torch.long))


def test_root_request_encodes_only_measured_history_and_keeps_endpoints(skeleton):
    from md_pmg.root_stage import make_root_request
    cfg = local_config()
    stats = MotionStatistics(cfg)
    tokenizer = Tokenizer(cfg).freeze()
    sample = physical_sample(skeleton)
    request, _ = make_root_request(sample, 8, 16, tokenizer, stats, cfg)
    changed = {**sample, "q": sample["q"].clone()}
    changed["q"][:, 8:] = 1.
    again, _ = make_root_request(changed, 8, 16, tokenizer, stats, cfg)
    torch.testing.assert_close(request.history_latent, again.history_latent, atol=0, rtol=0)
    assert request.history_latent.shape == (2, 2, 64)
    assert not request.known[:, :4, :5].any()
    assert request.known[:, 12:16, :5].all()
    assert not request.known[:, :16, :5].all(1).any()
    assert not hasattr(request, "start_anchor")


def test_root_only_backward_leaves_all_tokenizer_parameters_and_buffers_unchanged(skeleton):
    from md_pmg.root_stage import RootPredictor, make_root_request, root_loss, RootLossConfig
    cfg = local_config()
    stats = MotionStatistics(cfg)
    tokenizer = Tokenizer(cfg)
    before = {k: v.clone() for k, v in tokenizer.state_dict().items()}
    model = RootPredictor(cfg, tokenizer, stats).train()
    assert not hasattr(model, "body")
    request, batch = make_root_request(physical_sample(skeleton), 8, 16, tokenizer, stats, cfg)
    raw = model(request)
    loss, terms = root_loss(raw, request, batch, stats, RootLossConfig(), 25)
    loss.backward()
    assert torch.isfinite(loss)
    assert all(torch.isfinite(v) for v in terms.values())
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.root.parameters())
    assert all(p.grad is None and not p.requires_grad for p in tokenizer.parameters())
    assert not tokenizer.training
    for key, value in tokenizer.state_dict().items():
        torch.testing.assert_close(value, before[key], atol=0, rtol=0)


def test_root_actual_path_enforces_height_and_heading_and_supervises_fill_jumps(skeleton):
    from md_pmg.root_stage import make_root_request, resolve_root, root_loss, RootLossConfig
    cfg = local_config()
    stats = MotionStatistics(cfg)
    request, batch = make_root_request(
        physical_sample(skeleton), 8, 16, Tokenizer(cfg), stats, cfg,
        start_anchor="legacy_first_and_last",
    )
    # Give only mandatory endpoint constraints for a controlled analytic boundary.
    known = torch.zeros_like(request.known)
    known[:, :4, :5] = known[:, 12:16, :5] = True
    request = replace(request, known=known)
    raw = stats.root.normalize(batch["root"]).clone().requires_grad_()
    raw.data[:, 4:12, 2] += .2
    used = resolve_root(request, raw, stats)
    torch.testing.assert_close(used[:, :4], batch["root"][:, :4])
    torch.testing.assert_close(used[:, -4:], batch["root"][:, -4:])
    torch.testing.assert_close(used[..., 3:5].norm(dim=-1), torch.ones(2, 16))
    loss, terms = root_loss(raw, request, batch, stats, RootLossConfig(), 25)
    assert terms["velocity"] > 0 and terms["acceleration"] > 0
    loss.backward()
    assert raw.grad[:, 4:12, 2].abs().sum() > 0


def test_root_exact_dynamic_path_has_zero_loss_and_preserves_reference_speed(skeleton):
    from md_pmg.root_stage import make_root_request, root_loss, RootLossConfig, root_metrics
    cfg = local_config()
    stats = MotionStatistics(cfg)
    request, batch = make_root_request(physical_sample(skeleton), 8, 16, Tokenizer(cfg), stats, cfg)
    raw = stats.root.normalize(batch["root"])
    loss, _ = root_loss(raw, request, batch, stats, RootLossConfig(), 25)
    assert loss < 1e-10
    metrics = root_metrics(raw, request, batch, stats, 25)
    assert metrics["actual/position_rmse_m"] < 1e-7
    assert abs(float(metrics["actual/speed_rms_m_s"])-.25) < 1e-5
    assert abs(float(metrics["reference/speed_rms_m_s"])-.25) < 1e-5
    assert metrics["actual/seam_velocity_error_m_s"] < 1e-6


def test_root_train_entrypoint_does_not_dispatch_to_joint_generator(monkeypatch):
    import md_pmg.training as training
    import md_pmg.root_stage as root_stage
    monkeypatch.setattr(root_stage, "train_root", lambda settings, resume=None: "root-only")
    assert training.train({"stage": "root"}) == "root-only"


def test_root_derivatives_include_history_seam_and_ignore_invalid_neighbors():
    from md_pmg.root_stage import root_derivatives
    # At 1 Hz: positions [-1,0,1,3,6] => v=[1,2,3], a=[0,1,1].
    history = torch.tensor([[[-1., 0., 0., 1., 0.], [0., 0., 0., 1., 0.]]])
    future = torch.tensor([[[1., 0., 0., 1., 0.], [3., 0., 0., 1., 0.],
                            [6., 0., 0., 1., 0.]]])
    v, a, w, alpha, vm, am = root_derivatives(
        future, history, torch.tensor([[True, False, True]]), torch.ones(1, 2, dtype=torch.bool), 1)
    torch.testing.assert_close(v[..., 0], torch.tensor([[1., 2., 3.]]))
    torch.testing.assert_close(a[..., 0], torch.tensor([[0., 1., 1.]]))
    assert vm.tolist() == [[True, False, False]]
    assert am.tolist() == [[True, False, False]]


def test_root_request_disables_copying_the_whole_gt_path(skeleton, monkeypatch):
    import md_pmg.root_stage as root_stage
    cfg = local_config()
    stats = MotionStatistics(cfg)
    monkeypatch.setattr(root_stage, "sparse_conditions", lambda values, *args: (
        values.clone(), torch.ones_like(values, dtype=torch.bool)))
    request, _ = root_stage.make_root_request(physical_sample(skeleton), 8, 16,
                                              Tokenizer(cfg), stats, cfg)
    assert not request.known[:, :4, :5].any()
    assert request.known[:, 12:16, :5].all()
    assert not request.known[:, 4:12, :5].any()
    assert request.conditions[:, 4:12, :5].count_nonzero() == 0
