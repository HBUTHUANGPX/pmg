from types import SimpleNamespace

import pytest
import torch
import yaml

from md_pmg.body_model import prepare_body_request
from md_pmg.config import ModelConfig, Network
from md_pmg.features import MotionStatistics
from md_pmg.inference import make_request
from md_pmg.root_stage import (
    RootLossConfig,
    RootPredictor,
    allocate_corpus,
    apply_root_condition_contract,
    configure_corpus_sampling,
    future_frame_choices,
    make_root_request,
    mix_generated_root_history,
    physical_root_from_pose,
    recovery_reference_weight,
    root_join_valid,
    root_loss,
    sampling_log_values,
    time_pairs,
)
from md_pmg.tokenizer import Tokenizer


def tiny_config():
    network = Network(16, 1, 4, 32)
    return ModelConfig(
        coordinate_frame="z_up",
        decoder_representation="joint_local_v2",
        contact_head="raw_mse",
        tokenizer=network,
        root=network,
        body=network,
        latent_dim=64,
    )


def sample(skeleton, frames=32, batch=2):
    q = torch.zeros(batch, frames, 27)
    root_position = torch.zeros(batch, frames, 3)
    root_position[..., 0] = torch.arange(frames)[None]*.01
    root_position[..., 2] = .7
    position, rotation = skeleton.from_raw(
        q, root_position,
        torch.tensor((1., 0., 0., 0.)).expand(batch, frames, 4),
    )
    depth = torch.full((batch, 40, 40), .45)
    return dict(
        q=q, position=position, rotation=rotation,
        support_height=torch.zeros(batch, frames, 4),
        support_id=torch.zeros(batch, frames, 4, dtype=torch.long),
        erp=torch.stack((depth, torch.ones_like(depth)), 1),
        next_erp=torch.stack((depth+.1, torch.ones_like(depth)), 1),
        next_capture_time=torch.arange(batch, dtype=torch.float32)+8,
        origin=torch.zeros(batch, 3),
        yaw=torch.eye(3).expand(batch, 3, 3),
        scene_id=torch.arange(batch),
    )


class RecordingObserver:
    def __init__(self):
        self.prefix = None
        self.capture_time = None
        self.history = None

    def support(self, prefix, state):
        self.prefix = {key: value.clone() for key, value in prefix.items()}
        count, frames = prefix["q"].shape[:2]
        height = prefix["position"][..., 28:, 2].amin(-1, keepdim=True).expand(
            -1, -1, 4
        )
        return height, torch.zeros_like(height, dtype=torch.long)

    def rescan(self, prefix, state, capture_time, cached_next, history, augment):
        self.capture_time = capture_time.clone()
        self.history = history
        return cached_next + prefix["position"][:, -1, 0, :1, None]*.01


def test_root_request_uses_measured_history_anchor_and_only_goal_truth(skeleton):
    config = tiny_config()
    stats = MotionStatistics(config)
    tokenizer = Tokenizer(config)
    data = sample(skeleton)
    request, batch = make_root_request(
        data, 8, 16, tokenizer, stats, config, spatial_drop=1.
    )

    assert not request.known[:, :4, :5].any()
    assert request.known[:, 12:16, :5].all()
    assert request.known[:, 12:16, 2].all(), "goal z must never be masked"
    torch.testing.assert_close(
        request.conditions[:, 12:16, :5],
        stats.root.normalize(batch["root"][:, -4:]),
        atol=0, rtol=0,
    )
    history = stats.root.denormalize(request.history_root)
    assert not hasattr(request, "start_anchor")
    assert not hasattr(request, "time_contract")
    torch.testing.assert_close(batch["reference_history_root"],
                               physical_root_from_pose(
                                   data["position"][:, :8],
                                   data["rotation"][:, :8],
                               ), atol=0, rtol=0)

    legacy, _ = make_root_request(
        data, 8, 16, tokenizer, stats, config, spatial_drop=1.,
        start_anchor="legacy_first_and_last",
    )
    assert legacy.known[:, :4, :5].all()
    assert legacy.known[:, 12:16, :5].all()


def test_endpoint_holds_remain_valid_static_training_frames(skeleton):
    config = tiny_config()
    stats = MotionStatistics(config)
    tokenizer = Tokenizer(config)
    data = sample(skeleton)
    data["real_frame_mask"] = torch.zeros(2, 32, dtype=torch.bool)
    data["real_frame_mask"][:, 8:13] = True
    # Replayed endpoints extend the trajectory; they are not absent observations.
    for key in ("q", "position", "rotation", "support_height", "support_id"):
        data[key][:, :8] = data[key][:, 8:9]
        data[key][:, 13:] = data[key][:, 12:13]
    request, batch = make_root_request(
        data, 8, 16, tokenizer, stats, config, spatial_drop=1.
    )
    assert request.history_valid.all()
    assert request.generation_valid.all()
    assert request.known[:, 12:16, :5].all()
    torch.testing.assert_close(batch["root"][:, -4:, :3],
                               batch["root"][:, 4:5, :3].expand(-1, 4, -1))
    body_request, _ = prepare_body_request(data, 8, 16, tokenizer, stats, config)
    assert body_request.generation_valid.all()


def test_root_contract_preserves_middle_and_outside_constraints_but_no_copy(
        skeleton):
    config = tiny_config()
    stats = MotionStatistics(config)
    data = sample(skeleton)
    _, batch = make_root_request(
        data, 8, 16, Tokenizer(config), stats, config, spatial_drop=1.
    )
    known = torch.zeros(2, 24, config.explicit_dim, dtype=torch.bool)
    values = torch.zeros_like(known, dtype=torch.float32)
    known[..., :5] = True
    known[0, :16] = True
    known[1, :16] = False
    known[1, 5, :5] = True
    known[:, 20, :5] = True
    normalized = stats.root.normalize(batch["root"])
    result, _ = apply_root_condition_contract(
        known, values, normalized, "measured_history", generation_length=16,
        patch=config.patch,
    )
    assert not result[0, :12, :5].any(), "whole future Root copy mode stays off"
    assert result[1, 5, :5].all(), "optional middle Root condition survives"
    assert result[:, 20, :5].all(), "caller constraints outside generation survive"
    assert result[:, 12:16, :5].all(), "future goal including z is mandatory"


def test_body_request_matches_root_contract_and_keeps_sparse_nonroot_truth(
        skeleton, monkeypatch):
    import md_pmg.data as data_module

    config = tiny_config()
    stats = MotionStatistics(config)
    tokenizer = Tokenizer(config)
    data = sample(skeleton)

    def sparse(explicit, probability=.1):
        known = torch.zeros_like(explicit, dtype=torch.bool)
        known[..., :5] = True
        known[:, 3, 5:38] = True
        return torch.where(known, explicit, torch.zeros_like(explicit)), known

    monkeypatch.setattr(data_module, "sparse_conditions", sparse)
    request, batch = prepare_body_request(data, 8, 16, tokenizer, stats, config)
    assert not request.known[:, :4, :5].any()
    assert request.known[:, 12:16, :5].all()
    assert request.known[:, 3, 5:38].all()
    assert not hasattr(request, "start_anchor")
    assert batch["reference_history_root"].shape[:2] == (2, 8)


def test_online_constructor_preserves_optional_conditions_after_generation():
    config = tiny_config()
    stats = MotionStatistics(config)
    history_root = torch.zeros(1, 8, 5)
    history_root[..., 3] = 1
    future_values = torch.zeros(1, 24, config.explicit_dim)
    future_known = torch.zeros_like(future_values, dtype=torch.bool)
    future_values[:, 20, 0] = 3.
    future_known[:, 20, 0] = True
    request = make_request(
        Tokenizer(config), stats, history_root, torch.zeros(1, 8, 33),
        future_values, future_known, 16, torch.zeros(1, 2, 40, 40),
    )
    assert request.known[:, 20, 0].all()
    assert request.generation_valid.shape == (1, 16)
    assert not hasattr(request, "time_contract")


def test_frozen_decoder_structure_supports_variable_nonrectangular_lengths(skeleton):
    config = tiny_config()
    stats = MotionStatistics(config)
    tokenizer = Tokenizer(config)
    model = RootPredictor(config, tokenizer, stats)
    predictor = SimpleNamespace(
        config=config, stats=stats, tokenizer=tokenizer, root_model=model
    )
    from md_pmg.body_model import BodyPredictor
    predictor = BodyPredictor(config, tokenizer, model, stats)
    data = sample(skeleton, frames=124, batch=1)
    for history, generation in (
            (8, 28), (8, 52), (8, 80), (8, 96),
            (16, 28), (16, 52), (16, 80), (32, 28), (32, 52)):
        request, batch = prepare_body_request(
            data, history, generation, tokenizer, stats, config
        )
        decoded = predictor.decode(
            request, batch["root"],
            torch.zeros(1, generation//4, config.latent_dim),
        )
        if (history, generation) == (32, 52):
            assert history+generation == 84
        assert decoded.shape == (1, generation, config.decoded_dim)

    opts = dict(max_frames=124, time_pairs=[[8, 96], [32, 52]])
    assert time_pairs(opts) == [(8, 96), (32, 52)]
    with pytest.raises(ValueError, match="exceeds"):
        time_pairs(dict(max_frames=124, time_pairs=[[32, 96]]))


def test_half_batch_root_recovery_selects_erp_rows_once(skeleton, monkeypatch):
    config = tiny_config()
    stats = MotionStatistics(config)
    model = RootPredictor(config, Tokenizer(config), stats)
    data = sample(skeleton, frames=28)
    monkeypatch.setattr(torch, 'randperm',
                        lambda n, device=None: torch.arange(n-1, -1, -1, device=device))
    current, mask = mix_generated_root_history(
        model, data, history=8, generation=12, advance=4,
        observer=RecordingObserver(), probability=.5, step=0,
    )
    assert mask.tolist() == [False, True]
    assert current['erp'].shape == data['erp'].shape


def test_root_recovery_is_self_generated_never_uses_body_and_rescans_erp(
        skeleton):
    config = tiny_config()
    stats = MotionStatistics(config)
    tokenizer = Tokenizer(config)
    model = RootPredictor(config, tokenizer, stats)
    data = sample(skeleton, frames=28)
    data["real_frame_mask"] = torch.ones(2, 28, dtype=torch.bool)
    data["real_frame_mask"][:, -6:] = False
    observer = RecordingObserver()
    calls = []
    handle = model.root.register_forward_hook(lambda *_: calls.append(True))
    current, mask = mix_generated_root_history(
        model, data, history=8, generation=12, advance=4,
        observer=observer, probability=1., step=0,
    )
    handle.remove()

    assert mask.all() and len(calls) == 1
    assert not hasattr(model, "body")
    assert observer.prefix["q"].shape[:2] == (2, 12)
    assert not current["q"].requires_grad
    assert not current["position"].requires_grad
    torch.testing.assert_close(
        current["reference_history_q"],
        data["q"][:, 4:12],
        atol=0, rtol=0,
    )
    torch.testing.assert_close(current["q"][:, :8], data["q"][:, 4:12],
                               atol=0, rtol=0)
    assert torch.equal(
        current["real_frame_mask"], data["real_frame_mask"][:, 4:]
    )
    assert observer.history == 8
    assert not torch.equal(current["erp"], data["next_erp"])
    with pytest.raises(ValueError, match="ERP"):
        mix_generated_root_history(
            model, data, history=8, generation=12, advance=4,
            observer=None, probability=1., step=0,
        )


def test_recovery_ramp_and_join_loss_use_actual_dynamics(skeleton):
    config = tiny_config()
    stats = MotionStatistics(config)
    request, batch = make_root_request(
        sample(skeleton), 8, 16, Tokenizer(config), stats, config,
        spatial_drop=1.,
    )
    generated = torch.tensor([False, True])
    weight = recovery_reference_weight(16, generated, config.patch)
    torch.testing.assert_close(weight[0], torch.ones(16))
    assert weight[1, 0] == 0 and weight[1, 7] == 1
    torch.testing.assert_close(weight[1, :8], torch.arange(8)/7)

    raw = stats.root.normalize(batch["root"]).clone().requires_grad_()
    raw.data[:, 4:-4, 2] += .15
    batch["recovery_weight"] = weight
    loss, terms = root_loss(
        raw, request, batch, stats, RootLossConfig(), config.fps
    )
    assert terms["join"] > 0
    assert terms["velocity"] > 0
    assert terms["acceleration"] > 0
    loss.backward()
    assert raw.grad[:, 8:-4].abs().sum() > 0

    known = request.known[:, :16, :5]
    velocity_join, acceleration_join = root_join_valid(request, known)
    assert velocity_join[:, 0].all() and velocity_join[:, -4].all()
    assert acceleration_join.any()


def test_target_dynamics_use_reference_history_not_generated_history(skeleton):
    config = tiny_config()
    stats = MotionStatistics(config)
    data = sample(skeleton)
    reference = physical_root_from_pose(
        data["position"][:, :8], data["rotation"][:, :8]
    )
    data["reference_history_root"] = reference
    request, batch = make_root_request(
        data, 8, 16, Tokenizer(config), stats, config, spatial_drop=1.
    )
    target = batch["root"]
    reference_velocity = (
        reference[:, -1, :3]-reference[:, -2, :3]
    )*config.fps
    target_velocity = (target[:, 0, :3]-reference[:, -1, :3])*config.fps
    data["position"][:, :8] += 3.
    offset_request, offset_batch = make_root_request(
        data, 8, 16, Tokenizer(config), stats, config, spatial_drop=1.
    )
    torch.testing.assert_close(
        offset_batch["reference_history_root"], reference, atol=0, rtol=0
    )
    assert not torch.equal(offset_request.history_root,
                           request.history_root)
    offset_reference_velocity = (
        offset_batch["reference_history_root"][:, -1, :3]
        - offset_batch["reference_history_root"][:, -2, :3]
    )*config.fps
    torch.testing.assert_close(offset_reference_velocity, reference_velocity)
    assert torch.allclose(reference_velocity[:, 0], torch.full((2,), .25))
    assert torch.all(target_velocity[..., 0] > 0)


def test_balanced_sampler_api_is_called_from_config():
    calls = []

    class Corpus:
        def configure_sampling(self, **kwargs):
            calls.append(kwargs)

    configure_corpus_sampling(Corpus(), {
        "terrain_weights": {"flat": .5, "stair_up": .25, "stair_down": .25},
        "repeat_stair_endpoints": True,
    })
    assert calls == [dict(weights={"flat": .5, "stair_up": .25,
                                  "stair_down": .25},
                          repeat_stair_endpoints=True)]
    with pytest.raises(RuntimeError, match="configure_sampling"):
        configure_corpus_sampling(object(), {"terrain_weights": {"flat": 1.}})
    assert future_frame_choices(
        {"future_condition_lengths": [0]}, remaining=20
    ) == (0,)
    assert future_frame_choices({}, remaining=12) == (0, 4, 8, 12)
    allocated = []

    class BalancedCorpus:
        def allocate(self, batch_size, length, seed, step, core_length):
            allocated.append((batch_size, length, seed, step, core_length))
            self.last_sampling_plan = {"class_quotas": (4, 2, 3)}
            return [2, 3]

    counts, metadata = allocate_corpus(
        BalancedCorpus(), {"terrain_weights": {"flat": .5}},
        batch_size=5, length=144, core_length=112, seed=7, step=9,
    )
    assert counts == [2, 3]
    assert allocated == [(5, 144, 7, 9, 112)]
    assert metadata == {
        "global_class_quota": {"flat": 4, "up": 2, "down": 3}
    }
    assert sampling_log_values(
        BalancedCorpus(), counts, 144, 112, metadata
    ) == metadata


def test_fresh_candidate_configs_are_root_first_and_pairs_are_valid():
    from pathlib import Path
    configs = Path(__file__).resolve().parents[1]/"configs"
    root = yaml.safe_load((configs/"root_recovery_balanced.yaml").read_text())
    body = yaml.safe_load((configs/"body_recovery_balanced.yaml").read_text())
    for settings in (root, body):
        train = settings["train"]
        assert train["max_frames"] == 144
        assert train["start_anchor"] == "measured_history"
        assert set(train["generation_lengths"]) == {28, 52, 80, 96}
        assert train["future_condition_lengths"] == [0]
        assert train["generated_history_probability"] == .5
        assert train["terrain_weights"] == {
            "flat": .5, "stair_up": .25, "stair_down": .25
        }
        assert train["repeat_stair_endpoints"]
        assert settings["cache"].endswith("clean-forward-stairs-head29-20261022")
        assert time_pairs(train) == [tuple(pair) for pair in train["time_pairs"]]
        assert len(train["time_pairs"]) == 11
    assert root["output"] != body["output"]
    assert body["root_checkpoint"].startswith(root["output"])
    assert body["train"]["require_root_start_anchor"] is True


def test_root_cloud_metrics_keep_scalars_and_flatten_sampling_quotas():
    from md_pmg import root_stage
    row = {
        "train/loss/total": 1.25,
        "history_frames": 8,
        "future_metric_scope": "generation_including_endpoint_holds",
        "global_class_quota": {"flat": 256, "stair_up": 128, "stair_down": 128},
    }
    assert root_stage.root_cloud_metrics(row) == {
        "train/loss/total": 1.25,
        "history_frames": 8,
        "sampling/global_class_quota/flat": 256,
        "sampling/global_class_quota/stair_up": 128,
        "sampling/global_class_quota/stair_down": 128,
    }
    assert row["future_metric_scope"] == "generation_including_endpoint_holds"
    assert row["global_class_quota"] == {"flat": 256, "stair_up": 128, "stair_down": 128}
