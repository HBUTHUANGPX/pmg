"""Adversarial CPU tests for the standalone Z-up Root stage."""

from dataclasses import asdict
import random

import pytest
import torch

from md_pmg.config import ModelConfig, Network
from md_pmg.features import MotionStatistics
from md_pmg.generator import Request
from md_pmg.root_stage import (
    RootLossConfig,
    RootPredictor,
    make_root_request,
    resolve_root,
    root_loss,
    root_metrics,
)
from md_pmg.skeleton import JOINT_NAMES
from md_pmg.tokenizer import Tokenizer


def _config():
    return ModelConfig(
        decoder_representation="joint_local_v2",
        coordinate_frame="z_up",
        contact_head="raw_mse",
        tokenizer=Network(16, 1, 2, 32),
        root=Network(16, 1, 2, 32),
        body=Network(16, 1, 2, 32),
        latent_dim=8,
        patch=4,
        text_dim=4,
    )


def _request(cfg, stats, target, history_frames=8):
    batch, generation = target.shape[:2]
    history = torch.zeros(batch, history_frames, 5)
    history[:, :, 0] = torch.arange(history_frames)*.01-.01
    history[:, :, 3] = 1.
    conditions = torch.zeros(batch, generation, cfg.explicit_dim)
    known = torch.zeros_like(conditions, dtype=torch.bool)
    conditions[:, :4, :5] = stats.root.normalize(target[:, :4])
    conditions[:, -4:, :5] = stats.root.normalize(target[:, -4:])
    known[:, :4, :5] = True
    known[:, -4:, :5] = True
    return Request(
        stats.root.normalize(history),
        torch.zeros(batch, history_frames//cfg.patch, cfg.latent_dim),
        torch.ones(batch, history_frames, dtype=torch.bool),
        conditions,
        known,
        torch.ones(batch, generation, dtype=torch.bool),
        torch.zeros(batch, 2, 40, 40),
        torch.zeros(batch, 1, cfg.text_dim),
        torch.ones(batch, 1, dtype=torch.bool),
        torch.tensor((1., 0.)).expand(batch, 2),
    )


def _sample(cfg, history=8, generation=16):
    frames = history+generation
    batch = 1
    position = torch.zeros(batch, frames, 32, 3)
    position[..., 0] = torch.arange(frames)[None, :, None]*.01
    position[..., 2] = .7
    rotation = torch.eye(3).expand(batch, frames, 32, 3, 3).clone()
    return dict(
        q=torch.zeros(batch, frames, 27),
        position=position,
        rotation=rotation,
        support_height=torch.zeros(batch, frames, 4),
        support_id=torch.full((batch, frames, 4), -1, dtype=torch.long),
        erp=torch.zeros(batch, 2, 40, 40),
        origin=torch.zeros(batch, 3),
        yaw=torch.eye(3).expand(batch, 3, 3),
        scene_id=torch.zeros(batch, dtype=torch.long),
    )


def test_zero_raw_heading_has_finite_loss_and_backward():
    cfg = _config()
    stats = MotionStatistics(cfg)
    target = torch.zeros(2, 12, 5)
    target[..., 0] = torch.arange(1, 13)*.01
    target[..., 2] = .7
    target[..., 3] = -1.
    request = _request(cfg, stats, target)
    raw = torch.zeros_like(target, requires_grad=True)
    weights = RootLossConfig(
        root=0., actual_path=0., goal=0., heading=1., heading_norm=.1,
        velocity=0., acceleration=0., penetration=0.,
    )

    loss, terms = root_loss(raw, request, {"root": target}, stats, weights, cfg.fps)
    assert torch.isfinite(loss)
    assert all(torch.isfinite(value) for value in terms.values())
    assert terms["heading"] > 1.
    loss.backward()
    assert torch.isfinite(raw.grad).all()


def test_known_endpoints_keep_interior_join_dynamics_visible():
    cfg = _config()
    stats = MotionStatistics(cfg)
    target = torch.zeros(1, 12, 5)
    target[..., 0] = torch.arange(1, 13)*.01
    target[..., 2] = .7
    target[..., 3] = 1.
    request = _request(cfg, stats, target)

    raw = stats.root.normalize(target).clone()
    raw[:, :4, :3] -= 20.
    raw[:, -4:, :3] += 20.
    raw[:, 4:-4, 0] += 10.

    metrics = root_metrics(raw, request, {"root": target}, stats, cfg.fps)
    actual = resolve_root(request, raw, stats)

    torch.testing.assert_close(actual[:, :4], target[:, :4])
    torch.testing.assert_close(actual[:, -4:], target[:, -4:])
    assert metrics["actual/position_rmse_m"] > 1.
    assert metrics["actual/velocity_rmse_m_s"] > 50.
    assert metrics["actual/acceleration_rmse_m_s2"] > 100.
    assert metrics["actual/seam_position_error_m"] < 1e-6


def test_history_only_root_ignores_future_body_and_has_no_body_network():
    cfg = _config()
    torch.manual_seed(7)
    stats = MotionStatistics(cfg)
    tokenizer = Tokenizer(cfg)
    model = RootPredictor(cfg, tokenizer, stats).train()
    sample = _sample(cfg)
    request, _ = make_root_request(
        sample, 8, 16, tokenizer, stats, cfg, spatial_drop=1.,
    )
    changed = {key: value.clone() if torch.is_tensor(value) else value
               for key, value in sample.items()}
    changed["q"][:, 8:] = torch.linspace(-.4, .4, 16*27).reshape(1, 16, 27)
    changed_request, _ = make_root_request(
        changed, 8, 16, tokenizer, stats, cfg, spatial_drop=1.,
    )

    torch.testing.assert_close(request.history_latent, changed_request.history_latent,
                               atol=0, rtol=0)
    torch.testing.assert_close(request.conditions, changed_request.conditions,
                               atol=0, rtol=0)
    with torch.no_grad():
        original = model(request)
        after_body_change = model(changed_request)
    torch.testing.assert_close(original, after_body_change, atol=0, rtol=0)

    assert not hasattr(model, "body")
    assert not model.tokenizer.training
    assert all(not parameter.requires_grad for parameter in model.tokenizer.parameters())


def test_root_resume_rejects_changed_frozen_tokenizer(tmp_path, monkeypatch):
    import md_pmg.root_stage as root_stage
    import md_pmg.skeleton as skeleton_module
    import md_pmg.training as training
    from adam_atan2_pytorch import AdamAtan2
    from md_pmg.data import sha256

    cfg = _config()
    stats = MotionStatistics(cfg)
    tokenizer = Tokenizer(cfg)
    model = RootPredictor(cfg, tokenizer, stats)
    optimizer = AdamAtan2(model.root.parameters(), lr=1e-3)

    cache = tmp_path/"cache"
    cache.mkdir()
    manifest = cache/"manifest.json"
    manifest.write_text("{}")
    urdf = tmp_path/"robot.urdf"
    urdf.write_text("test urdf")
    original_tokenizer = tmp_path/"tokenizer-original.pt"
    current_tokenizer = tmp_path/"tokenizer-current.pt"
    original_tokenizer.write_bytes(b"original")
    current_tokenizer.write_bytes(b"different")
    checkpoint = tmp_path/"step-0000001.pt"
    torch.save(dict(
        stage="root",
        step=1,
        model=model.state_dict(),
        statistics=stats.state_dict(),
        model_config=asdict(cfg),
        optimizer=optimizer.state_dict(),
        urdf_sha256=sha256(urdf),
        joint_names=JOINT_NAMES,
        manifest_sha256=sha256(manifest),
        rng=[dict(length=random.Random(0).getstate(),
                  cpu=torch.random.get_rng_state(), cuda=None)],
        tokenizer_sha256=sha256(original_tokenizer),
    ), checkpoint)

    class StubCorpus:
        def __init__(self, *_args, **_kwargs):
            self.manifest = {"urdf_sha256": sha256(urdf)}
            self.allocation = [0]

        def validate_length(self, _frames):
            pass

    class StubSkeleton:
        def __init__(self, _path):
            self.urdf = urdf

        def to(self, _device):
            return self

    monkeypatch.setattr(root_stage, "Corpus", StubCorpus)
    monkeypatch.setattr(skeleton_module, "Skeleton", StubSkeleton)
    monkeypatch.setattr(training, "_distributed", lambda: (0, 1, 0))
    monkeypatch.setattr(
        training, "load_tokenizer",
        lambda *_args, **_kwargs: (Tokenizer(cfg), MotionStatistics(cfg), cfg),
    )
    monkeypatch.setattr(training, "_start_logger", lambda *_args, **_kwargs: (None, None))
    settings = dict(
        cache=str(cache),
        urdf=str(urdf),
        tokenizer_checkpoint=str(current_tokenizer),
        output=str(tmp_path/"output"),
        model=asdict(cfg),
        loss={"penetration": 0.},
        train=dict(
            device="cpu",
            seed=1,
            steps=1,
            history_lengths=[8],
            generation_lengths=[16],
            max_frames=32,
            batch_size=1,
            microbatch=1,
            learning_rate=1e-3,
            warmup_steps=1,
            gradient_clip=1.,
            checkpoint_every=1,
            log_every=1,
            precision="fp32",
        ),
    )

    with pytest.raises(ValueError, match="tokenizer"):
        root_stage.train_root(settings, resume=checkpoint)
