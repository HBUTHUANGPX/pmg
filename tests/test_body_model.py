from types import SimpleNamespace

import pytest
import torch

from md_pmg.body_model import (
    BodyPredictor,
    choose_root_path,
    mix_generated_history,
    prepare_body_request,
)
from md_pmg.config import ModelConfig, Network
from md_pmg.features import MotionStatistics, root_conditions
from md_pmg.local_motion import canonicalize, heading, heading_matrix
from md_pmg.root_stage import RootPredictor
from md_pmg.tokenizer import Tokenizer


HISTORY, ADVANCE, GENERATION, FUTURE = 8, 4, 12, 4
FRAMES = HISTORY + ADVANCE + GENERATION + FUTURE


@pytest.fixture
def tiny(skeleton):
    network = Network(16, 1, 4, 32)
    config = ModelConfig(
        coordinate_frame="z_up",
        decoder_representation="joint_local_v2",
        contact_head="raw_mse",
        tokenizer=network,
        root=network,
        body=network,
        latent_dim=64,
    )
    stats = MotionStatistics(config)
    tokenizer = Tokenizer(config)
    root_model = RootPredictor(config, tokenizer, stats)
    model = BodyPredictor(config, tokenizer, root_model, stats)
    return SimpleNamespace(config=config, stats=stats, tokenizer=tokenizer,
                           root_model=root_model, model=model)


def physical_sample(skeleton, batch=3):
    frame = torch.arange(FRAMES, dtype=torch.float32)
    q = torch.sin(frame[None, :, None] * torch.arange(1, 28)[None, None, :] * .07) * .08
    q = q.expand(batch, -1, -1).clone()
    root_position = torch.zeros(batch, FRAMES, 3)
    root_position[..., 0] = frame * .012
    root_position[..., 2] = .72
    quaternion = torch.tensor((1., 0., 0., 0.)).expand(batch, FRAMES, 4)
    position, rotation = skeleton.from_raw(q, root_position, quaternion)
    depth = torch.full((batch, 40, 40), .45)
    next_depth = torch.full((batch, 40, 40), .65)
    valid = torch.ones(batch, 40, 40, dtype=torch.bool)
    sample = dict(
        q=q,
        position=position,
        rotation=rotation,
        support_height=torch.zeros(batch, FRAMES, 4),
        support_id=torch.zeros(batch, FRAMES, 4, dtype=torch.long),
        erp=torch.stack((depth, valid.to(depth.dtype)), 1),
        next_erp=torch.stack((next_depth, valid.to(next_depth.dtype)), 1),
        next_capture_time=torch.arange(batch, dtype=torch.float32) * .25 + HISTORY + ADVANCE,
        origin=torch.zeros(batch, 3),
        yaw=torch.eye(3).expand(batch, 3, 3),
        scene_id=torch.arange(batch),
    )
    return canonicalize(sample)


def _root(path):
    angle = heading(path["rotation"][..., 0, :, :])
    return torch.cat((path["position"][..., 0, :3],
                      angle.cos()[..., None], angle.sin()[..., None]), -1)


def _clone_state(module):
    return {name: value.detach().clone() for name, value in module.state_dict().items()}


def _assert_state_equal(module, expected):
    actual = module.state_dict()
    assert actual.keys() == expected.keys()
    for name, value in actual.items():
        torch.testing.assert_close(value, expected[name], atol=0, rtol=0)


class RecordingObserver:
    def __init__(self):
        self.support_prefix = None
        self.support_state = None
        self.rescan_prefix = None
        self.rescan_state = None
        self.capture_time = None
        self.cached_next = None
        self.history = None
        self.augment = None

    def support(self, prefix, state):
        self.support_prefix = {key: value.clone() for key, value in prefix.items()}
        self.support_state = {key: value.clone() for key, value in state.items()}
        count, frames = prefix["q"].shape[:2]
        height = prefix["position"][..., 28:, 2].amin(-1, keepdim=True).expand(-1, -1, 4)
        owner = torch.zeros(count, frames, 4, dtype=torch.long, device=prefix["q"].device)
        return height, owner

    def rescan(self, prefix, state, capture_time, cached_next, history, augment):
        self.rescan_prefix = {key: value.clone() for key, value in prefix.items()}
        self.rescan_state = {key: value.clone() for key, value in state.items()}
        self.capture_time = capture_time.clone()
        self.cached_next = cached_next.clone()
        self.history = history
        self.augment = augment
        observation = cached_next.clone()
        offset = prefix["position"][:, -1, 0, :1, None]
        observation[:, 0] = observation[:, 0] + .125 + offset
        return observation


def test_prepare_body_request_uses_physical_endpoints_and_actual_history(tiny, skeleton,
                                                                          monkeypatch):
    import md_pmg.data as data

    sample = physical_sample(skeleton)
    sample["reference_history_q"] = sample["q"][:, :HISTORY] + .013
    sample["reference_history_rotation"] = sample["rotation"][:, :HISTORY, 0]
    values, sparse = data.training_request(
        sample, HISTORY, GENERATION, tiny.tokenizer, tiny.stats, tiny.config
    )

    def all_root_known(explicit, probability=.1):
        known = torch.zeros_like(explicit, dtype=torch.bool)
        known[..., :5] = True
        known[:, 5, 5:38] = True
        known[:, 7, 38:] = True
        return torch.where(known, explicit, torch.zeros_like(explicit)), known

    monkeypatch.setattr(data, "sparse_conditions", all_root_known)
    request, batch = prepare_body_request(
        sample, HISTORY, GENERATION, tiny.tokenizer, tiny.stats, tiny.config
    )

    physical_root = _root({
        "position": sample["position"][:, HISTORY:HISTORY+GENERATION],
        "rotation": sample["rotation"][:, HISTORY:HISTORY+GENERATION],
    })
    torch.testing.assert_close(batch["root"], physical_root)
    torch.testing.assert_close(batch["history_rotation"], sample["rotation"][:, :HISTORY, 0])
    torch.testing.assert_close(batch["reference_history_q"],
                               sample["reference_history_q"])
    torch.testing.assert_close(batch["reference_history_rotation"],
                               sample["reference_history_rotation"])
    assert not request.known[:, :4, :5].any()
    assert request.known[:, GENERATION-4:GENERATION, :5].all()
    assert not request.known[:, 4:GENERATION-4, :5].any()
    assert request.known[:, 5, 5:38].all()
    assert request.known[:, 7, 38:].all()
    torch.testing.assert_close(
        request.conditions[:, :4, :5],
        torch.zeros_like(request.conditions[:, :4, :5]),
    )
    torch.testing.assert_close(
        request.conditions[:, GENERATION-4:GENERATION, :5],
        tiny.stats.root.normalize(physical_root[:, -4:]),
    )


def test_root_condition_is_exact_physical_local_condition(tiny, skeleton):
    sample = physical_sample(skeleton)
    request, batch = prepare_body_request(
        sample, HISTORY, GENERATION, tiny.tokenizer, tiny.stats, tiny.config
    )
    root_path = batch["root"].clone()
    condition = tiny.model.root_condition(request, root_path)
    combined = torch.cat(
        (tiny.stats.root.denormalize(request.history_root), root_path), 1
    )
    expected = tiny.stats.condition.normalize(root_conditions(
        combined,
        tiny.config.fps,
        request.history_valid.sum(1) + request.generation_valid.sum(1),
        local=True,
    ))
    torch.testing.assert_close(condition, expected, atol=0, rtol=0)
    assert condition.shape == (3, HISTORY+GENERATION, 4)
    assert not condition.requires_grad


def test_geometry_time_stratification_covers_uniform_marginals_without_compaction():
    from md_pmg.body_model import sample_body_time
    histogram = torch.zeros(10)
    total_low = 0
    for step in range(1000):
        time, index = sample_body_time(7, 10, 2, "cpu", step=step)
        assert index.shape[0] in (2, 3)
        assert (time.index_select(0, index) <= 2).all()
        assert (time <= 2).sum() == index.shape[0]
        total_low += index.shape[0]
        histogram += torch.bincount(time, minlength=10)
    assert total_low == 2100
    assert ((histogram/7000-.1).abs() < .015).all()


def test_forward_backward_is_finite_and_keeps_frozen_modules_bit_exact(tiny, skeleton):
    sample = physical_sample(skeleton)
    request, batch = prepare_body_request(
        sample, HISTORY, GENERATION, tiny.tokenizer, tiny.stats, tiny.config
    )
    target = batch["latent"].detach().requires_grad_()
    root_path = batch["root"].clone().requires_grad_()
    noise = torch.randn_like(target)
    time = torch.arange(3) % tiny.config.diffusion_steps
    tokenizer_before = _clone_state(tiny.tokenizer)
    root_before = _clone_state(tiny.root_model)

    tiny.model.train()
    assert tiny.model.body.training
    assert not tiny.tokenizer.training
    assert not tiny.root_model.training
    trainable = tuple(name for name, value in tiny.model.named_parameters()
                      if value.requires_grad)
    assert trainable
    assert all(name.startswith("body.") for name in trainable)

    prediction, decoded = tiny.model(request, target, root_path, time=time, noise=noise)
    loss = prediction.square().mean() + decoded.square().mean()
    decoder_grad, = torch.autograd.grad(decoded.square().mean(), prediction,
                                        retain_graph=True)
    assert torch.isfinite(prediction).all()
    assert torch.isfinite(decoded).all()
    assert torch.isfinite(decoder_grad).all()
    assert decoder_grad.abs().sum() > 0

    optimizer = torch.optim.AdamW(tiny.model.body.parameters(), lr=.001)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    assert loss.isfinite()
    assert root_path.grad is None
    assert target.grad is None
    assert tiny.model.body.terrain.projection.weight.grad.abs().sum() > 0
    assert all(value.grad is None for value in tiny.tokenizer.parameters())
    assert all(value.grad is None for value in tiny.root_model.parameters())
    optimizer.step()

    _assert_state_equal(tiny.tokenizer, tokenizer_before)
    _assert_state_equal(tiny.root_model, root_before)
    assert not tiny.tokenizer.training
    assert not tiny.root_model.training


def test_choose_root_path_mixes_exact_rows_with_fixed_gpu_subset(tiny, skeleton):
    sample = physical_sample(skeleton)
    request, batch = prepare_body_request(
        sample, HISTORY, GENERATION, tiny.tokenizer, tiny.stats, tiny.config
    )
    truth = batch["root"].clone()
    calls = []
    handle = tiny.root_model.root.register_forward_hook(lambda *args: calls.append(True))

    true_path, true_mask = choose_root_path(
        tiny.model, request, truth, predicted_probability=0, step=0
    )
    torch.testing.assert_close(true_path, truth, atol=0, rtol=0)
    assert not true_mask.any()
    assert not calls

    predicted_path, predicted_mask = choose_root_path(
        tiny.model, request, truth, predicted_probability=1, step=1
    )
    handle.remove()
    assert predicted_mask.all()
    assert len(calls) == 1
    torch.testing.assert_close(predicted_path[:, -4:], truth[:, -4:], atol=1e-6, rtol=1e-6)
    assert not torch.equal(predicted_path[:, :-4], truth[:, :-4])

    odd_request = request
    odd_truth = truth[:3]
    _, even_mask = choose_root_path(
        tiny.model, odd_request, odd_truth, predicted_probability=.5, step=0
    )
    _, odd_mask = choose_root_path(
        tiny.model, odd_request, odd_truth, predicted_probability=.5, step=1
    )
    assert int(even_mask.sum()) == 1
    assert int(odd_mask.sum()) == 2


def test_generate_runs_root_once_restores_body_training_and_returns_physical_contract(
        tiny, skeleton):
    sample = physical_sample(skeleton)
    request, batch = prepare_body_request(
        sample, HISTORY, GENERATION, tiny.tokenizer, tiny.stats, tiny.config
    )
    calls = []
    handle = tiny.root_model.root.register_forward_hook(lambda *args: calls.append(True))
    tiny.model.train()

    executed, latent, decoded = tiny.model.generate(
        request, steps=3, noise=torch.zeros(3, GENERATION//4, 64), decode_frames=4
    )
    assert len(calls) == 1
    assert tiny.model.body.training
    assert not tiny.tokenizer.training
    assert not tiny.root_model.training
    torch.testing.assert_close(executed, tiny.stats.root.normalize(
        tiny.stats.root.denormalize(executed)), atol=0, rtol=0)
    assert latent.shape == (3, GENERATION//4, 64)
    assert decoded.shape == (3, 4, 37)
    assert not executed.requires_grad and not latent.requires_grad and not decoded.requires_grad

    path, _ = choose_root_path(
        tiny.model, request, batch["root"], predicted_probability=1, step=0
    )
    calls.clear()
    tiny.model.generate(request, steps=2, root_path=path,
                        decode_frames=4)
    handle.remove()
    assert not calls


def test_prefix_decode_builds_condition_from_the_whole_future(tiny, skeleton):
    sample = physical_sample(skeleton)
    request, batch = prepare_body_request(
        sample, HISTORY, GENERATION, tiny.tokenizer, tiny.stats, tiny.config
    )
    latent = batch["latent"].detach()
    full = tiny.model.decode(request, batch["root"], latent)
    prefix = tiny.model.decode(request, batch["root"], latent, decode_frames=4)
    torch.testing.assert_close(prefix, full[:, :4], atol=1e-6, rtol=1e-5)
    with pytest.raises(ValueError, match="multiple of 4"):
        tiny.model.decode(request, batch["root"], latent, decode_frames=3)


def test_mix_generated_history_preserves_future_reference_and_aligns_observer(
        tiny, skeleton):
    sample = physical_sample(skeleton)
    observer = RecordingObserver()
    current, mask = mix_generated_history(
        tiny.model,
        sample,
        HISTORY,
        GENERATION,
        ADVANCE,
        skeleton,
        observer,
        probability=.5,
        steps=3,
        step=0,
    )

    assert int(mask.sum()) == 1
    assert current["q"].shape[1] == HISTORY + GENERATION + FUTURE
    torch.testing.assert_close(
        current["q"][:, HISTORY:],
        sample["q"][:, ADVANCE+HISTORY:],
        atol=0,
        rtol=0,
    )
    torch.testing.assert_close(
        current["reference_history_q"],
        sample["q"][:, ADVANCE:ADVANCE+HISTORY],
        atol=0,
        rtol=0,
    )
    local_yaw = heading_matrix(-heading(sample["rotation"][:, ADVANCE, 0]))
    torch.testing.assert_close(
        current["reference_history_rotation"],
        local_yaw[:, None]
        @ sample["rotation"][:, ADVANCE:ADVANCE+HISTORY, 0],
        atol=1e-6,
        rtol=1e-5,
    )
    shifted_q = sample["q"][:, ADVANCE:ADVANCE+HISTORY]
    torch.testing.assert_close(current["q"][~mask, :HISTORY],
                               shifted_q[~mask], atol=0, rtol=0)
    assert not torch.equal(current["q"][mask, :HISTORY], shifted_q[mask])
    assert observer.history == HISTORY
    assert observer.augment is True
    torch.testing.assert_close(observer.capture_time,
                               sample["next_capture_time"][mask])
    torch.testing.assert_close(observer.cached_next, sample["next_erp"][mask])
    torch.testing.assert_close(observer.support_state["origin"], sample["origin"][mask])
    torch.testing.assert_close(observer.support_state["yaw"], sample["yaw"][mask])
    torch.testing.assert_close(observer.support_state["scene_id"],
                               sample["scene_id"][mask])
    torch.testing.assert_close(observer.rescan_prefix["q"], observer.support_prefix["q"])
    torch.testing.assert_close(observer.rescan_prefix["position"],
                               observer.support_prefix["position"])
    assert observer.support_prefix["q"].shape[1] == HISTORY + ADVANCE
    expected_support = observer.support_prefix["position"][..., 28:, 2].amin(
        -1, keepdim=True
    ).expand(-1, -1, 4)[:, ADVANCE:ADVANCE+HISTORY]
    torch.testing.assert_close(current["support_height"][mask, :HISTORY],
                               expected_support, atol=0, rtol=0)
    torch.testing.assert_close(current["scene_id"], sample["scene_id"], atol=0, rtol=0)
    torch.testing.assert_close(current["erp"][~mask], sample["next_erp"][~mask],
                               atol=0, rtol=0)
    assert not torch.equal(current["erp"][mask], sample["next_erp"][mask])
    assert not current["q"].requires_grad
    assert not current["position"].requires_grad


def test_hot_paths_do_not_use_tensor_scalar_host_conversions(tiny, skeleton, monkeypatch):
    sample = physical_sample(skeleton)
    request, batch = prepare_body_request(
        sample, HISTORY, GENERATION, tiny.tokenizer, tiny.stats, tiny.config
    )

    def forbidden(*args, **kwargs):
        raise AssertionError("data-dependent tensor host conversion")

    for name in ("item", "tolist", "nonzero", "cpu"):
        monkeypatch.setattr(torch.Tensor, name, forbidden)
    path, mask = choose_root_path(
        tiny.model, request, batch["root"], predicted_probability=.5, step=0
    )
    assert path.shape == batch["root"].shape
    assert mask.dtype == torch.bool
    tiny.model.generate(request, steps=2, root_path=batch["root"], decode_frames=4)
