"""Independent direct Root training. No Body network or Decoder execution."""

from contextlib import nullcontext
from dataclasses import asdict, dataclass
import json
import math
import os
from pathlib import Path
import random
import time

import torch
from torch import nn
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.nn import functional as F
from tqdm import trange
import yaml

from .config import ModelConfig
from .data import Corpus, features, sparse_conditions, sha256
from .features import quaternion_to_matrix, wrap
from .generator import Branch, Request
from .local_motion import canonicalize, encoder_body, explicit, heading_matrix
from .losses import mean_valid, mean_per_sample, huber
from .pbfm_history import PBFMHistoryBank


START_ANCHOR_FRAMES = 4
TOKENIZER_MAX_FRAMES = 124
START_ANCHOR_MODES = ("measured_history", "legacy_first_and_last")


@dataclass
class RootLossConfig:
    root: float = 1.
    actual_path: float = 1.
    goal: float = 1.
    heading: float = 1.
    heading_norm: float = .1
    velocity: float = .1
    acceleration: float = .01
    join: float = .1
    penetration: float = .01


def validate_time_contract(history, generation, *, patch=4,
                           max_tokenizer_frames=TOKENIZER_MAX_FRAMES):
    """Validate the actual H/G pair used by the frozen causal Tokenizer."""
    if (history < START_ANCHOR_FRAMES or generation <= 2*START_ANCHOR_FRAMES
            or history % patch or generation % patch):
        raise ValueError(
            "History and generation need complete four-frame blocks and an "
            "unknown segment between the history and goal anchors"
        )
    if history+generation > max_tokenizer_frames:
        raise ValueError(
            f"History plus generation ({history}+{generation}) exceeds the "
            f"frozen Tokenizer maximum of {max_tokenizer_frames} frames"
        )


def time_pairs(opts, *, patch=4):
    """Return explicit non-rectangular H/G choices, or an old-config product."""
    explicit = opts.get("time_pairs", opts.get("history_generation_pairs"))
    if explicit is None:
        pairs = [(int(h), int(g)) for h in opts["history_lengths"]
                 for g in opts["generation_lengths"]]
    else:
        pairs = []
        for value in explicit:
            if not isinstance(value, (list, tuple)) or len(value) != 2:
                raise ValueError("time_pairs entries must be [history, generation]")
            pairs.append((int(value[0]), int(value[1])))
        if not pairs:
            raise ValueError("time_pairs must not be empty")
    max_frames = int(opts.get("max_frames", TOKENIZER_MAX_FRAMES))
    for history, generation in pairs:
        validate_time_contract(history, generation, patch=patch,
                               max_tokenizer_frames=min(
                                   max_frames, TOKENIZER_MAX_FRAMES))
    return pairs


def configure_corpus_sampling(corpus, opts):
    """Apply the optional balanced terrain sampler after integration."""
    if "terrain_weights" not in opts:
        return
    configure = getattr(corpus, "configure_sampling", None)
    if configure is None:
        raise RuntimeError(
            "terrain_weights requires Corpus.configure_sampling(weights=..., "
            "repeat_stair_endpoints=...)"
        )
    configure(weights=opts["terrain_weights"],
              repeat_stair_endpoints=opts.get("repeat_stair_endpoints", True))


def allocate_corpus(corpus, opts, batch_size, length, core_length, seed, step):
    """Allocate against padded windows while preserving the core-class mass."""
    if "terrain_weights" in opts:
        allocation = corpus.allocate(
            batch_size, length, seed, step, core_length=int(core_length)
        )
    else:
        allocation = corpus.allocate(batch_size, length, seed, step)
    if "terrain_weights" in opts:
        quotas = corpus.last_sampling_plan["class_quotas"]
        metadata = {
            "global_class_quota": {
                name: int(quota)
                for name, quota in zip(("flat", "up", "down"), quotas)
            }
        }
    else:
        metadata = {}
    return allocation, metadata


def sampling_log_values(corpus, allocation, length, core_length, metadata=None):
    """Expose the deterministic CPU allocation metadata on rank zero."""
    return dict(metadata)


def root_cloud_metrics(row):
    """Keep scope metadata in JSON; send numeric quota series to SwanLab."""
    metrics = dict(row)
    metrics.pop("future_metric_scope", None)
    quotas = metrics.pop("global_class_quota", {})
    metrics.update({f"sampling/global_class_quota/{key}": value
                    for key, value in quotas.items()})
    return metrics


def future_frame_choices(opts, remaining, patch=4):
    """Baseline F=0 when configured; old configs retain randomized context."""
    configured = opts.get(
        "future_condition_lengths",
        opts.get("future_frames", opts.get("future_condition_frames")),
    )
    if configured is None:
        return tuple(range(0, remaining+1, patch))
    choices = tuple(int(value) for value in configured)
    if (not choices or any(value < 0 or value % patch for value in choices)
            or max(choices) > remaining):
        raise ValueError(
            "future_frames must be nonnegative four-frame blocks that fit "
            "inside max_frames"
        )
    return choices


def apply_root_condition_contract(known, conditions, normalized_root,
                                  start_anchor, *, generation_length=None,
                                  patch=START_ANCHOR_FRAMES):
    """Install the only future Root conditions allowed by the time contract.

    The final four goal frames always keep xyz and heading, including z. The
    measured-history anchor is already in Request.history_root and is never
    copied into future frame zero.
    """
    if start_anchor not in START_ANCHOR_MODES:
        raise ValueError(f"Unknown start_anchor: {start_anchor}")
    generation = (normalized_root.shape[1] if generation_length is None
                  else int(generation_length))
    if generation > normalized_root.shape[1]:
        raise ValueError("Generation exceeds available Root conditions")
    if generation <= 2*patch:
        raise ValueError("Generation needs a free segment between both anchors")
    known = known.clone()
    conditions = conditions.clone()
    future_known = known[:, :generation, :5]
    future_conditions = conditions[:, :generation, :5]
    if start_anchor == "measured_history":
        # A whole-future Root copy is not a valid generation task. Kill that
        # mode, but retain sparse caller-supplied middle constraints.
        whole_copy = future_known.all((1, 2))
        future_known[whole_copy] = False
        future_conditions[whole_copy] = 0
    # The first future block is the prediction seam. Clear Root only; body
    # constraints and any explicit constraints outside generation survive.
    future_known[:, :patch] = False
    future_conditions[:, :patch] = 0
    goal = slice(generation-patch, generation)
    future_known[:, goal] = True
    future_conditions[:, goal] = normalized_root[:, goal]
    if start_anchor == "legacy_first_and_last":
        future_known[:, :patch] = True
        future_conditions[:, :patch] = normalized_root[:, :patch]
    return known, conditions


class RootPredictor(nn.Module):
    def __init__(self, config, tokenizer, stats):
        super().__init__()
        self.config, self.tokenizer, self.stats = config, tokenizer.freeze(), stats
        self.root = Branch(config)

    def train(self, mode=True):
        super().train(mode)
        self.tokenizer.eval()
        return self

    def forward(self, request):
        return self.root(request, self.root.terrain(request.erp))

    @torch.no_grad()
    def generate(self, request):
        raw = self(request)
        return raw, resolve_root(request, raw, self.stats)


def physical_root_from_pose(position, rotation):
    """Root [xyz, cos, sin] from window-local positions and link rotations."""
    angle = torch.atan2(rotation[..., 0, 1, 0], rotation[..., 0, 0, 0])
    return torch.cat(
        (position[..., 0, :3], angle.cos()[..., None], angle.sin()[..., None]),
        -1,
    )


def canonicalize_reference_root(position, rotation, sample):
    """Apply the exact window canonicalization to measured reference poses."""
    angle = torch.atan2(
        sample["rotation"][:, 0, 0, 1, 0],
        sample["rotation"][:, 0, 0, 0, 0],
    )
    yaw = heading_matrix(-angle)
    transformed = torch.einsum("bij,btnj->btni", yaw, position)
    origin = torch.einsum(
        "bij,bj->bi", yaw, sample["position"][:, 0, 0]
    )
    transformed = transformed-origin[:, None, None]
    transformed_rotation = yaw[:, None, None] @ rotation
    return physical_root_from_pose(transformed, transformed_rotation)


@torch.no_grad()
def make_root_request(sample, history, generation, tokenizer, stats, config,
                      spatial_drop=.1, start_anchor="measured_history"):
    """Encode measured history and condition only the final four goal frames.

    Root is [x,y,z,cos(yaw),sin(yaw)] in the shared first-frame local frame.
    Sparse body/endpoint constraints retain the existing interface. Whole-path
    Root conditioning is disabled here: it would make this task a copy operation.
    The output starts at ``history``; the start anchor is measured frames
    [history-4, history). ``legacy_first_and_last`` exists only for evaluating
    old checkpoints whose training contract supplied future frame zero.
    """
    validate_time_contract(history, generation, patch=config.patch)
    if sample["position"].shape[1] < history+generation:
        raise ValueError("Sample does not cover history plus generation")
    gh, bh = features(sample, config, 0, history)
    go, bo = features(sample, config, history)
    valid_h = torch.ones(gh.shape[:2], device=gh.device, dtype=torch.bool)
    history_latent = tokenizer.encode(
        encoder_body(bh, sample["q"][:, :history], stats), valid_h, standardized=True)
    values = explicit(go, bo, sample["q"][:, history:], stats)
    condition, known = sparse_conditions(values, spatial_drop)
    known, condition = apply_root_condition_contract(
        known, condition, values[..., :5], start_anchor,
        generation_length=generation, patch=config.patch
    )
    condition = torch.where(known, values, torch.zeros_like(values))
    valid_g = torch.ones(go.shape[0], generation, device=go.device, dtype=torch.bool)
    request = Request(stats.root.normalize(gh), history_latent, valid_h,
                      condition, known, valid_g, sample["erp"],
                      gh.new_zeros(gh.shape[0], 1, config.text_dim), valid_h[:, :1],
                      gh[:, 0, 3:5])
    reference_history_root = sample.get("reference_history_root")
    if reference_history_root is None:
        reference_history_root = physical_root_from_pose(
            sample["position"][:, :history], sample["rotation"][:, :history]
        )
    batch = dict(root=go[:, :generation], body=bo[:, :generation],
                 q=sample["q"][:, history:history+generation],
                 history_q=sample["q"][:, :history],
                 position=sample["position"][:, history:history+generation],
                 rotation=sample["rotation"][:, history:history+generation],
                 origin=sample["origin"], yaw=sample["yaw"], scene_id=sample["scene_id"],
                 reference_history_root=reference_history_root)
    return request, batch


def resolve_root(request, raw, stats):
    """The actual physical path: unit heading and exact known Root samples.

    This function is shared by training, validation and Root-only inference.
    It applies no temporal smoothing or interpolation.
    """
    physical = stats.root.denormalize(raw.float())
    direction = physical[..., 3:5]
    fallback = torch.zeros_like(direction)
    fallback[..., 0] = 1
    direction = F.normalize(torch.where(direction.norm(dim=-1, keepdim=True) > 1e-6,
                                        direction, fallback), dim=-1)
    physical = torch.cat((physical[..., :3], direction), -1)
    n = raw.shape[1]
    known = request.known[:, :n, :5] & request.generation_valid[..., None]
    constraints = stats.root.denormalize(request.conditions[:, :n, :5])
    return torch.where(known, constraints, physical)


def root_derivatives(path, history, valid, history_valid, fps):
    full = torch.cat((history[:, -2:], path), 1)
    velocity = (full[:, 1:, :3]-full[:, :-1, :3])*fps
    angle = torch.atan2(full[..., 4], full[..., 3])
    omega = wrap(angle[:, 1:]-angle[:, :-1])*fps
    velocity_valid = torch.cat((history_valid[:, -1:], valid), 1)
    velocity_valid = velocity_valid[:, :-1] & velocity_valid[:, 1:]
    acceleration_valid = torch.cat((history_valid[:, -2:-1] & history_valid[:, -1:],
                                    velocity_valid), 1)
    acceleration_valid = acceleration_valid[:, :-1] & acceleration_valid[:, 1:]
    return (velocity[:, 1:], (velocity[:, 1:]-velocity[:, :-1])*fps,
            omega[:, 1:], (omega[:, 1:]-omega[:, :-1])*fps,
            velocity_valid, acceleration_valid)


def root_join_valid(request, known):
    """Velocity/acceleration pairs crossing the measured or goal joins."""
    history_frames = request.history_root.shape[1]
    fixed = known[:, :, :3].all(-1)
    # Measured history is the start anchor; future fixed/free state is explicit.
    states = torch.cat((request.history_valid, fixed), 1)
    transitions = states[:, 1:] != states[:, :-1]
    velocity = transitions[:, history_frames-1:]
    # Include the first history->future join even when a legacy first block is
    # conditioned, so it remains a real boundary rather than a zero target.
    velocity[:, 0] = True
    acceleration = velocity.clone()
    if acceleration.shape[1] > 1:
        acceleration[:, 1:] |= velocity[:, :-1]
    return velocity, acceleration


def root_loss(raw, request, batch, stats, weights, fps, scene=None, surface=None):
    valid = request.generation_valid
    actual = resolve_root(request, raw, stats)
    target = batch["root"]
    normalized = stats.root.normalize(target)
    physical_raw = stats.root.denormalize(raw.float())
    target_angle = torch.atan2(target[..., 4], target[..., 3])
    direction = physical_raw[..., 3:5]
    fallback = torch.zeros_like(direction)
    fallback[..., 0] = 1
    unit_direction = F.normalize(torch.where(direction.norm(dim=-1, keepdim=True) > 1e-6,
                                             direction, fallback), dim=-1)
    known = request.known[:, :raw.shape[1], :5] & valid[..., None]
    history = stats.root.denormalize(request.history_root)
    reference_history = batch.get("reference_history_root", history)
    pv, pa, pw, palpha, vm, am = root_derivatives(actual, history, valid, request.history_valid, fps)
    tv, ta, tw, talpha, _, _ = root_derivatives(
        target, reference_history, valid, request.history_valid, fps
    )
    recovery = batch.get("recovery_weight")
    if recovery is None:
        recovery = raw.new_ones(raw.shape[:2])
    recovery = recovery.to(device=raw.device, dtype=raw.dtype).clamp(0., 1.)
    position_recovery = torch.cat(
        (recovery[..., None].expand(-1, -1, 3),
         raw.new_ones(*recovery.shape, 2)),
        -1,
    )
    velocity = mean_valid(huber(pv-tv), vm)+mean_valid(huber(pw-tw), vm)
    acceleration = (mean_valid(huber((pa-ta)/10), am)
                    +mean_valid(huber((palpha-talpha)/10), am))
    join_velocity, join_acceleration = root_join_valid(request, known)
    join = (mean_valid(huber(pv-tv), vm & join_velocity)
            +mean_valid(huber(pw-tw), vm & join_velocity)
            +mean_valid(huber((pa-ta)/10), am & join_acceleration)
            +mean_valid(huber((palpha-talpha)/10), am & join_acceleration))
    terms = dict(
        root=mean_valid(huber(raw.float()-normalized)*position_recovery, valid),
        actual_path=mean_valid(
            huber(stats.root.normalize(actual)-normalized)*position_recovery, valid),
        goal=mean_per_sample(huber(raw.float()-request.conditions[:, :raw.shape[1], :5]), known),
        heading=mean_valid((unit_direction-target[..., 3:5]).square().sum(-1)/2, valid),
        heading_norm=mean_valid((physical_raw[..., 3:5].norm(dim=-1)-1).square(), valid),
        velocity=velocity, acceleration=acceleration,
        join=join,
        penetration=raw.new_zeros(()),
    )
    if weights.penetration and surface is not None:
        # Cached reference shape attached to predicted Root: only Root receives
        # gradients. This proxy cannot certify future Body collision avoidance.
        delta = torch.atan2(actual[..., 4], actual[..., 3])-target_angle
        turn = heading_matrix(delta)
        p = (turn[..., None, :, :] @
             (batch["position"]-target[..., None, :3])[..., None]).squeeze(-1)+actual[..., None, :3]
        r = turn[..., None, :, :] @ batch["rotation"]
        points = surface(p, r)
        points = torch.einsum("btpc,bcd->btpd", points+batch["origin"][:, None, None], batch["yaw"])
        distance = scene.distance(points, batch["scene_id"])
        terms["penetration"] = mean_valid(((-distance-.005).clamp_min(0)/.05).square().mean(-1), valid)
    total = sum(getattr(weights, name)*value for name, value in terms.items())
    return total, terms


@torch.no_grad()
def root_metrics(raw, request, batch, stats, fps):
    target = batch["root"]
    history = stats.root.denormalize(request.history_root)
    reference_history = batch.get("reference_history_root", history)

    def derive(path):
        return root_derivatives(path, history, request.generation_valid, request.history_valid, fps)[:4]

    def rms(value):
        return mean_valid(value.square(), request.generation_valid).sqrt()

    reference_velocity, reference_acceleration, reference_omega, reference_alpha = (
        root_derivatives(
            target, reference_history, request.generation_valid,
            request.history_valid, fps,
        )[:4]
    )
    ref = (reference_velocity, reference_acceleration,
           reference_omega, reference_alpha)
    result = {"reference/speed_rms_m_s": rms(ref[0].norm(dim=-1)),
              "reference/acceleration_rms_m_s2": rms(ref[1].norm(dim=-1)),
              "reference/angular_speed_rms_rad_s": rms(ref[2]),
              "reference/angular_acceleration_rms_rad_s2": rms(ref[3])}
    for name, path in (("raw", stats.root.denormalize(raw.float())),
                       ("actual", resolve_root(request, raw, stats))):
        velocity, acceleration, omega, alpha = derive(path)
        error = wrap(torch.atan2(path[..., 4], path[..., 3])-
                     torch.atan2(target[..., 4], target[..., 3])).abs()
        values = dict(position_rmse_m=rms(path[..., :3]-target[..., :3]),
                      heading_mae_rad=mean_valid(error, request.generation_valid),
                      speed_rms_m_s=rms(velocity.norm(dim=-1)),
                      acceleration_rms_m_s2=rms(acceleration.norm(dim=-1)),
                      velocity_rmse_m_s=rms(velocity-ref[0]),
                      acceleration_rmse_m_s2=rms(acceleration-ref[1]),
                      angular_speed_rmse_rad_s=rms(omega-ref[2]),
                      angular_acceleration_rmse_rad_s2=rms(alpha-ref[3]),
                      seam_position_error_m=(path[:, 0, :3]-target[:, 0, :3]).norm(dim=-1).mean(),
                      seam_velocity_error_m_s=(velocity[:, 0]-ref[0][:, 0]).norm(dim=-1).mean(),
                      seam_acceleration_error_m_s2=(acceleration[:, 0]-ref[1][:, 0]).norm(dim=-1).mean())
        fixed = request.known[:, :path.shape[1], :3].all(-1)
        free = request.generation_valid & ~fixed
        joins = torch.cat((torch.zeros_like(fixed[:, :1]), fixed[:, 1:] != fixed[:, :-1]), 1)
        joins &= request.generation_valid
        joins[:, 0] = True
        values["free_position_rmse_m"] = mean_valid((path[..., :3]-target[..., :3]).square(), free).sqrt()
        values["constraint_join_velocity_rmse_m_s"] = mean_valid((velocity-ref[0]).square(), joins).sqrt()
        values["constraint_join_acceleration_rmse_m_s2"] = mean_valid(
            (acceleration-ref[1]).square(), joins & request.generation_valid
        ).sqrt()
        result.update({f"{name}/{key}": value for key, value in values.items()})
    return result


def _recovery_count(batch_size, probability, step):
    if not 0 <= probability <= 1:
        raise ValueError("generated_history_probability must be in [0,1]")
    scaled = batch_size*probability
    count = int(math.floor(scaled))
    if scaled-count > 1e-12 and int(step) % 2:
        count += 1
    return min(batch_size, max(0, count))


def recovery_reference_weight(frames, generated, patch=4):
    """Ramp true-reference weight 0->1 over the first eight frames per sample."""
    weight = torch.ones(generated.shape[0], frames,
                        device=generated.device, dtype=torch.float32)
    ramp = min(8, 2*patch, frames)
    if ramp:
        sequence = torch.arange(
            ramp, device=generated.device, dtype=torch.float32
        )/max(ramp-1, 1)
        weight[:, :ramp] = sequence
        weight[~generated, :ramp] = 1
    return weight


@torch.no_grad()
def mix_generated_root_history(model, sample, history, generation, advance,
                               observer, probability=.5, step=0,
                               noise_bank=None, noise_probability=.5):
    """Root-only recovery: advance a window using a frozen Root prediction.

    Selected rows generate the Root prefix once from the same sampled clip and
    true-seed request. Their true q and tilt are rigidly transported onto that
    Root prefix. ERP is rescanned from the generated state; a cached image is
    never presented as an observation of the changed Root. Body is not invoked.

    With a noise bank, the recovered fraction is unchanged. Eligible recovered
    rows are split between aligned PBFM noisy history and self-generated
    history; generation runs only for the latter subset.
    """
    config = model.config
    patch = config.patch
    if observer is None:
        raise ValueError(
            "Generated Root history requires an ERP/body observation helper; "
            "refusing to reuse cached ERP for a changed Root"
        )
    if (history < 4 or history % patch or generation < 4
            or generation % patch or advance < patch or advance % patch
            or advance >= generation-patch):
        raise ValueError("Invalid history, generation, or four-frame advance")
    if not 0 <= noise_probability <= 1:
        raise ValueError("pbfm_noise_probability must be in [0,1]")
    total_frames = sample["q"].shape[1]
    if total_frames < history+advance+generation:
        raise ValueError("Sample lacks history, advance, and generation frames")
    for key in ("next_erp", "next_capture_time"):
        if key not in sample:
            raise ValueError(f"Sample requires {key}")

    batch_size = sample["q"].shape[0]
    count = _recovery_count(batch_size, probability, step)
    index = torch.randperm(batch_size, device=sample["q"].device)[:count]
    recovered = torch.zeros(batch_size, dtype=torch.bool, device=sample["q"].device)
    recovered.index_fill_(0, index, True)
    noisy = torch.zeros_like(recovered)
    generated = recovered.clone()

    current = {}
    for key, value in sample.items():
        if (isinstance(value, torch.Tensor) and value.ndim >= 2
                and value.shape[0] == batch_size and value.shape[1] == total_frames):
            current[key] = value[:, advance:].clone()
        else:
            current[key] = value
    reference_q = sample.get("reference_history_q", sample["q"])
    if reference_q.shape[1] == total_frames:
        reference_q = reference_q[:, advance:advance+history]
    elif reference_q.shape[1] >= history:
        reference_q = reference_q[:, :history]
    else:
        raise ValueError("reference_history_q lacks a complete history")
    current["reference_history_q"] = reference_q.clone()
    source_rotation = sample.get(
        "reference_history_rotation", sample["rotation"][:, :, 0]
    )
    if source_rotation.shape[1] == total_frames:
        source_rotation = source_rotation[:, advance:advance+history]
    elif source_rotation.shape[1] >= history:
        source_rotation = source_rotation[:, :history]
    else:
        raise ValueError("reference_history_rotation lacks a complete history")
    current["reference_history_rotation"] = source_rotation.clone()
    current["erp"] = sample["next_erp"].clone()
    current["capture_time"] = sample["next_capture_time"].clone()
    reference_position = current["position"][:, :history].clone()
    reference_rotation = current["rotation"][:, :history].clone()

    noisy_index = index[:0]
    gathered = None
    noisy_position = noisy_rotation = None
    if count and noise_bank is not None and noise_probability > 0:
        clip_index = sample["clip_index"].index_select(0, index)
        eligible = noise_bank.has_noise(clip_index)
        candidates = index[eligible]
        noisy_count = _recovery_count(
            len(candidates), noise_probability, step
        )
        if noisy_count:
            order = torch.randperm(len(candidates), device=sample["q"].device)
            noisy_index = candidates.index_select(0, order[:noisy_count])
            gathered = noise_bank.gather(
                sample["clip_index"].index_select(0, noisy_index),
                sample["source_frame"].index_select(0, noisy_index)[
                    :, :history+advance
                ],
            )
            if gathered["q"].shape[1] < history+advance:
                raise ValueError("Noise bank returned too few prefix frames")
            # A selected variant that crosses an invalid interval is not
            # repaired. It falls back to generated history for this row.
            usable = gathered["valid"].all(1)
            if (gathered["valid"].shape != gathered["q"].shape[:2]
                    or gathered["root_position"].shape[:2] != gathered["q"].shape[:2]
                    or gathered["root_quaternion"].shape[:2] != gathered["q"].shape[:2]):
                raise ValueError("Noise bank tensors disagree on [B,T]")
            noisy_index = noisy_index[usable]
            cached_geometry = {key: gathered[key][usable] for key in ("position", "rotation")
                               if key in gathered}
            gathered = dict(
                q=gathered["q"][usable],
                root_position=gathered["root_position"][usable],
                root_quaternion=gathered["root_quaternion"][usable],
                valid=gathered["valid"][usable],
                **cached_geometry,
            )
            noisy.index_fill_(0, noisy_index, True)
            generated = recovered & ~noisy

            if len(noisy_index):
                state = {
                    key: current[key].index_select(0, noisy_index)
                    for key in ("origin", "yaw", "scene_id")
                }
                if "position" in gathered:
                    noisy_position = torch.einsum(
                        "bij,btnj->btni", state["yaw"].float(), gathered["position"]
                    )-state["origin"][:, None, None]
                    noisy_rotation = state["yaw"][:, None, None] @ gathered["rotation"]
                else:
                    local_root = torch.einsum(
                        "bij,btj->bti", state["yaw"].float(), gathered["root_position"].float()
                    )-state["origin"][:, None]
                    local_rotation = (state["yaw"].float()[:, None]
                                      @ quaternion_to_matrix(gathered["root_quaternion"].float()))
                    noisy_position, noisy_rotation = observer.skeleton(
                        gathered["q"].float(), local_root, local_rotation)

    if count:
        generated_index = index[generated.index_select(0, index)]
        generated_prefix = None
        if len(generated_index):
            selected = {
                key: value.index_select(0, generated_index)
                if isinstance(value, torch.Tensor) and value.ndim and value.shape[0] == batch_size
                else value
                for key, value in sample.items()
            }
            seed_request, seed_batch = make_root_request(
                selected, history, generation, model.tokenizer, model.stats, config
            )
            was_training = model.training
            model.eval()
            try:
                _, generated_root = model.generate(seed_request)
            finally:
                model.train(was_training)
            generated_root = generated_root[:, :advance].detach()
            true_root = seed_batch["root"][:, :advance].detach()
            target_angle = torch.atan2(true_root[..., 4], true_root[..., 3])
            actual_angle = torch.atan2(generated_root[..., 4], generated_root[..., 3])
            turn = heading_matrix(actual_angle-target_angle)
            future_position = selected["position"][:, history:history+advance]
            future_rotation = selected["rotation"][:, history:history+advance]
            transported_position = (
                turn[..., None, :, :]
                @ (future_position-true_root[..., None, :3])[..., None]
            ).squeeze(-1)+generated_root[..., None, :3]
            transported_rotation = turn[..., None, :, :] @ future_rotation
            generated_prefix = dict(
                q=torch.cat((selected["q"][:, :history],
                             selected["q"][:, history:history+advance]), 1),
                position=torch.cat((selected["position"][:, :history],
                                    transported_position), 1),
                rotation=torch.cat((selected["rotation"][:, :history],
                                    transported_rotation), 1),
            )

        changed = index.clone()
        changed_lookup = torch.zeros(batch_size, dtype=torch.long,
                                     device=index.device)
        changed_lookup[changed] = torch.arange(len(index), device=index.device)
        prefix_q = sample["q"].new_zeros(len(index), history+advance, 27)
        prefix_position = sample["position"].new_zeros(
            len(index), history+advance, sample["position"].shape[-2], 3
        )
        prefix_rotation = sample["rotation"].new_zeros(
            len(index), history+advance, sample["rotation"].shape[-3], 3, 3
        )
        if generated_prefix is not None:
            columns = changed_lookup.index_select(0, generated_index)
            for key, output in (
                ("q", prefix_q),
                ("position", prefix_position),
                ("rotation", prefix_rotation),
            ):
                output.index_copy_(0, columns, generated_prefix[key])
        if gathered is not None and len(noisy_index):
            columns = changed_lookup.index_select(0, noisy_index)
            prefix_q.index_copy_(0, columns, gathered["q"])
            prefix_position.index_copy_(0, columns, noisy_position)
            prefix_rotation.index_copy_(0, columns, noisy_rotation)

        state = {
            key: value.index_select(0, index)
            for key, value in current.items()
            if key in ("origin", "yaw", "scene_id")
        }
        prefix = dict(q=prefix_q, position=prefix_position,
                      rotation=prefix_rotation)
        support_height, support_id = observer.support(prefix, state)
        expected = (count, history+advance)
        if support_height.shape[:2] != expected or support_id.shape[:2] != expected:
            raise ValueError("observer.support must return [B,H+A,4]")
        shifted = slice(advance, advance+history)
        current["q"][:, :history].index_copy_(0, index, prefix["q"][:, shifted])
        current["position"][:, :history].index_copy_(
            0, index, prefix["position"][:, shifted]
        )
        current["rotation"][:, :history].index_copy_(
            0, index, prefix["rotation"][:, shifted]
        )
        current["support_height"][:, :history].index_copy_(
            0, index, support_height[:, shifted]
        )
        current["support_id"][:, :history].index_copy_(
            0, index, support_id[:, shifted]
        )
        cached_next = sample["next_erp"].index_select(0, index)
        observation = observer.rescan(
            prefix, state,
            sample["next_capture_time"].index_select(0, index), cached_next,
            history=(torch.where(noisy.index_select(0, index), 0, history)
                     if noise_bank is not None else history), augment=True,
        )
        if observation.shape != cached_next.shape:
            raise ValueError("observer.rescan must return [B,2,40,40]")
        current["erp"].index_copy_(0, index, observation)

    local_yaw = heading_matrix(-torch.atan2(
        current["rotation"][:, 0, 0, 1, 0],
        current["rotation"][:, 0, 0, 0, 0],
    ))
    current["reference_history_rotation"] = (
        local_yaw[:, None] @ current["reference_history_rotation"]
    )
    current["reference_history_root"] = canonicalize_reference_root(
        reference_position, reference_rotation, current
    )
    history_kind = torch.zeros(
        batch_size, dtype=torch.long, device=sample["q"].device
    )
    history_kind.masked_fill_(generated, 1)
    if count and noise_bank is not None and noise_probability > 0:
        history_kind.masked_fill_(noisy, 2)
    current["history_kind"] = history_kind
    current = canonicalize(current)
    return current, recovered


def train_root(settings, resume=None):
    from adam_atan2_pytorch import AdamAtan2
    from .training import _distributed, _start_logger, _atomic_torch_save, load_tokenizer
    from .geometry import RobotSurface
    from .skeleton import Skeleton, JOINT_NAMES

    rank, world, local = _distributed()
    opts = settings["train"]
    device = torch.device(f"cuda:{local}" if world > 1 else opts["device"])
    if device.type == "cuda" and device.index is None:
        device = torch.device("cuda:0")
    torch.set_num_threads(opts.get("cpu_threads", 2))
    torch.manual_seed(opts["seed"])
    config = ModelConfig.from_dict(settings["model"])
    weights = RootLossConfig(**settings.get("loss", {}))
    start_anchor = opts.get("start_anchor", "measured_history")
    if start_anchor not in START_ANCHOR_MODES:
        raise ValueError(f"Unknown start_anchor: {start_anchor}")
    choices = time_pairs(opts, patch=config.patch)
    recovery_probability = float(opts.get("generated_history_probability", 0.))
    if not 0 <= recovery_probability <= 1:
        raise ValueError("generated_history_probability must be in [0,1]")
    noise_probability = float(opts.get("pbfm_noise_probability", 0.))
    if not 0 <= noise_probability <= 1:
        raise ValueError("pbfm_noise_probability must be in [0,1]")
    if noise_probability and not recovery_probability:
        raise ValueError(
            "pbfm_noise_probability requires generated-history recovery and observer"
        )
    advances = tuple(int(value) for value in opts.get("history_advances", ()))
    if recovery_probability and not advances:
        raise ValueError("Generated Root history requires history_advances")
    for advance in advances:
        if advance < config.patch or advance % config.patch:
            raise ValueError("history_advances must contain complete four-frame blocks")
    if recovery_probability:
        max_advance = max(advances)
        for history, generation in choices:
            if history+max_advance+generation > opts["max_frames"]:
                raise ValueError(
                    "Each Root (history, generation) pair must fit the longest "
                    "generated-history advance inside max_frames"
                )
    output = Path(settings["output"])
    output.mkdir(parents=True, exist_ok=True)
    corpus = Corpus(settings["cache"], device, rank=rank, world=world,
                    progress=rank == 0, raycast=recovery_probability > 0)
    configure_corpus_sampling(corpus, opts)
    corpus.validate_length(opts["max_frames"])
    skeleton = Skeleton(settings["urdf"]).to(device)
    urdf_hash = sha256(skeleton.urdf)
    if urdf_hash != corpus.manifest["urdf_sha256"]:
        raise ValueError("Root URDF differs from cached FK")
    tokenizer, stats, tokenizer_config = load_tokenizer(settings["tokenizer_checkpoint"], device, urdf_hash)
    config.validate_tokenizer(tokenizer_config)
    observer = None
    if recovery_probability:
        from .body_observation import BodyObservation
        observer = BodyObservation(
            corpus.ray_scenes, skeleton, settings["urdf"], device
        )
        observer.validate_cache(
            corpus.observation_contract, corpus.manifest["erp_view"]
        )
    noise_bank = None
    if noise_probability:
        noise_bank = PBFMHistoryBank(corpus, skeleton=skeleton)
        if not any(row.get("noise_cache") for row in corpus.global_records):
            raise ValueError(
                "pbfm_noise_probability requires corpus records with noise_cache"
            )
    raw = RootPredictor(config, tokenizer, stats).to(device)
    optimizer = AdamAtan2(raw.root.parameters(), lr=opts["learning_rate"])
    manifest_hash = sha256(Path(settings["cache"])/"manifest.json")
    tokenizer_hash = sha256(settings["tokenizer_checkpoint"])
    saved = torch.load(resume, map_location="cpu", weights_only=False) if resume else None
    start = 0
    if saved:
        if (saved["stage"] != "root" or saved["model_config"] != asdict(config)
                or saved["manifest_sha256"] != manifest_hash):
            raise ValueError("Root resume stage/model/cache differs")
        if saved["tokenizer_sha256"] != tokenizer_hash:
            raise ValueError("Root resume tokenizer checkpoint differs")
        saved_contract = saved.get("training_contract", {})
        if saved_contract.get("start_anchor", "legacy_first_and_last") != start_anchor:
            raise ValueError(
                "Root checkpoint training start-anchor contract differs; "
                "start a fresh Root run instead of relabeling old weights"
            )
        if float(saved_contract.get("pbfm_noise_probability", 0.)) != noise_probability:
            raise ValueError("Root checkpoint PBFM noise probability differs")
        if (noise_bank is not None
                and saved_contract.get("pbfm_noise_cache_digest")
                != noise_bank.cache_digest):
            raise ValueError("Root checkpoint PBFM noise cache differs")
        raw.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        start = saved["step"]
    model = DDP(raw, device_ids=[local], broadcast_buffers=False) if world > 1 else raw
    raw.train()
    surface = RobotSurface(skeleton).to(device) if weights.penetration else None
    run_id = opts.get("swanlab_run_id") or (saved or {}).get("swanlab_run_id")
    logger, run_id = _start_logger(opts, settings, output, resume, run_id, rank, world)
    rng = random.Random(opts["seed"]+start)
    torch.manual_seed(opts["seed"]+rank+start)
    if saved:
        if len(saved["rng"]) != world:
            raise ValueError("Exact Root resume requires the original world size")
        state = saved["rng"][rank]
        rng.setstate(state["length"])
        torch.random.set_rng_state(state["cpu"])
        if device.type == "cuda":
            torch.cuda.set_rng_state(state["cuda"], device)
    if rank == 0:
        (output/"config.yaml").write_text(yaml.safe_dump(settings, sort_keys=False))
        (output/"allocation.json").write_text(json.dumps(dict(frames_per_rank=corpus.allocation,
                                                              global_batch=opts["batch_size"], world_size=world)))
    trace = (output/"metrics.jsonl").open("a") if rank == 0 else None
    timer = time.perf_counter()

    def save(step):
        state = dict(length=rng.getstate(), cpu=torch.random.get_rng_state(),
                     cuda=torch.cuda.get_rng_state(device) if device.type == "cuda" else None)
        states = [None]*world
        if world > 1:
            dist.all_gather_object(states, state)
        else:
            states[0] = state
        if rank == 0:
            _atomic_torch_save(dict(stage="root", step=step, model=raw.state_dict(),
                                    statistics=stats.state_dict(), model_config=asdict(config),
                                    optimizer=optimizer.state_dict(), settings=settings,
                                    urdf_sha256=urdf_hash, joint_names=JOINT_NAMES,
                                    manifest_sha256=manifest_hash, rng=states,
                                    tokenizer_sha256=tokenizer_hash,
                                    training_contract=dict(
                                        start_anchor=start_anchor,
                                        time_pairs=[list(pair) for pair in choices],
                                        history_advances=list(advances),
                                        generated_history_probability=recovery_probability,
                                        pbfm_noise_probability=noise_probability,
                                        pbfm_noise_cache_digest=(
                                            noise_bank.cache_digest
                                            if noise_bank is not None else None
                                        ),
                                        generated_history_warmup_steps=int(opts.get(
                                            "generated_history_warmup_steps",
                                            opts.get("warmup_steps", 0))),
                                        recovery_reference_ramp_frames=min(8, 2*config.patch),
                                        future_condition_lengths=(
                                            list(opts["future_condition_lengths"])
                                            if opts.get("future_condition_lengths") is not None
                                            else list(opts["future_frames"])
                                            if opts.get("future_frames") is not None
                                            else list(opts["future_condition_frames"])
                                            if opts.get("future_condition_frames") is not None
                                            else None),
                                        max_frames=opts["max_frames"],
                                        tokenizer_max_frames=TOKENIZER_MAX_FRAMES,
                                        root_direct=True,
                                    ),
                                    swanlab_run_id=run_id), output/f"step-{step:07d}.pt")
        if world > 1:
            dist.barrier(device_ids=[local])

    try:
        recovery_warmup = int(opts.get(
            "generated_history_warmup_steps", opts.get("warmup_steps", 0)
        ))
        for step in trange(start+1, opts["steps"]+1, desc="Train Root only", disable=rank != 0, mininterval=2.):
            h, g = rng.choice(choices)
            a = (rng.choice(advances)
                 if observer is not None and step > recovery_warmup else 0)
            remaining = opts["max_frames"]-h-g-a
            if remaining < 0:
                raise ValueError("Root history/gen/advance exceeds max_frames")
            configured_future = (
                opts.get(
                    "future_condition_lengths",
                    opts.get("future_frames", opts.get("future_condition_frames")),
                )
                is not None
            )
            future_choices = future_frame_choices(
                opts, remaining, config.patch
            )
            f = future_choices[0] if configured_future else rng.choice(
                future_choices
            )
            length = h+a+g+f
            lr = opts["learning_rate"]*min(1., step/max(1, opts["warmup_steps"]))
            lr *= .5*(1+math.cos(math.pi*max(0., (step-opts["warmup_steps"])/
                                             max(1, opts["steps"]-opts["warmup_steps"]))))
            for group in optimizer.param_groups:
                group["lr"] = lr
            optimizer.zero_grad(set_to_none=True)
            core_length = h+a+g
            allocation, plan_metadata = allocate_corpus(
                corpus, opts, opts["batch_size"], length, core_length,
                opts["seed"], step,
            )
            count = allocation[rank]
            logged = rank == 0 and count > 0 and (step == start+1 or step % opts["log_every"] == 0)
            totals = {}
            for begin in range(0, max(count, 1), opts["microbatch"]):
                size = min(opts["microbatch"], count-begin) if count else 1
                sample = (corpus.sample(size, length, h,
                                        next_history=h+a if observer is not None else None)
                          if count else corpus.placeholder(size, length, h))
                sample = canonicalize(sample)
                if observer is not None and a > 0 and count:
                    sample, history_mask = mix_generated_root_history(
                        raw, sample, h, g, a, observer,
                        probability=recovery_probability, step=step+begin,
                        noise_bank=noise_bank,
                        noise_probability=noise_probability,
                    )
                else:
                    history_mask = torch.zeros(
                        size, device=device, dtype=torch.bool
                    )
                history_kind = sample.get("history_kind")
                if history_kind is None:
                    history_kind = torch.zeros(
                        size, device=device, dtype=torch.long
                    )
                generated_history_mask = history_kind.eq(1)
                noisy_history_mask = history_kind.eq(2)
                history_mask = generated_history_mask | noisy_history_mask
                request, batch = make_root_request(sample, h, g, raw.tokenizer, stats, config)
                batch["generated_history_mask"] = generated_history_mask
                batch["noisy_history_mask"] = noisy_history_mask
                batch["recovery_weight"] = recovery_reference_weight(
                    g, history_mask, config.patch
                )
                sync = model.no_sync() if world > 1 and begin+size < count else nullcontext()
                with sync:
                    with torch.autocast(device_type=device.type, dtype=torch.bfloat16,
                                        enabled=opts.get("precision", "fp32") == "bf16" and device.type == "cuda"):
                        prediction = model(request)
                    loss, terms = root_loss(prediction, request, batch, stats, weights, config.fps,
                                            corpus.scene, surface) if count else (prediction.sum()*0, {})
                    (loss*size*world/opts["batch_size"] if count else loss).backward()
                if logged:
                    values = {"loss/total": loss.detach(), **{f"loss/{k}": v.detach() for k, v in terms.items()}}
                    values.update(root_metrics(prediction, request, batch, stats, config.fps))
                    values["mix/generated_history_fraction"] = (
                        generated_history_mask.float().mean()
                    )
                    values["mix/noisy_history_fraction"] = (
                        noisy_history_mask.float().mean()
                    )
                    values["mix/recovered_history_fraction"] = (
                        history_mask.float().mean()
                    )
                    if noise_bank is not None:
                        noisy_count = noisy_history_mask.sum().clamp_min(1)
                        reference_q = sample.get("reference_history_q", sample["q"][:, :h])
                        q_error = (sample["q"][:, :h]-reference_q).square().mean((1, 2))
                        measured_root = physical_root_from_pose(
                            sample["position"][:, :h], sample["rotation"][:, :h]
                        )
                        root_error = (measured_root[..., :3]-batch["reference_history_root"][..., :3]).square().mean((1, 2))
                        values["input/noisy_history_joint_rmse_rad"] = (
                            (q_error*noisy_history_mask).sum()/noisy_count
                        ).sqrt()
                        values["input/noisy_history_root_position_rmse_m"] = (
                            (root_error*noisy_history_mask).sum()/noisy_count
                        ).sqrt()
                    real_future = sample.get("real_frame_mask")
                    if real_future is None:
                        real_future = torch.ones(
                            size, g, dtype=torch.bool, device=device
                        )
                    else:
                        real_future = real_future[:, h:h+g].bool()
                    real_frames = real_future.sum()
                    padded_frames = (~real_future).sum()
                    future_frames = real_future.numel()
                    values.update(
                        **{
                            "data/future_real_frames": real_frames,
                            "data/future_padded_frames": padded_frames,
                            "data/future_real_fraction": real_frames/future_frames,
                            "data/future_padded_fraction": padded_frames/future_frames,
                        }
                    )
                    actual = resolve_root(request, prediction, stats)
                    actual_position_error = (
                        actual[..., :3]-batch["root"][..., :3]
                    ).square().mean(-1)
                    values["actual/unpadded_position_rmse_m"] = (
                        (actual_position_error*real_future).sum()
                        /real_frames.clamp_min(1)
                    ).sqrt()
                    for key, value in values.items():
                        totals[key] = totals.get(key, 0.)+value*size/count
            norm = nn.utils.clip_grad_norm_(raw.root.parameters(), opts["gradient_clip"], error_if_nonfinite=True)
            optimizer.step()
            if logged:
                totals["gradient_norm"] = norm.detach()
                values = torch.stack(tuple(totals.values())).float().cpu().tolist()
                if not all(math.isfinite(v) for v in values):
                    raise FloatingPointError(f"Nonfinite Root metric at step {step}")
                row = {f"train/{k}": v for k, v in zip(totals, values)}
                row.update(learning_rate=lr, updates_per_second=(step-start)/(time.perf_counter()-timer),
                           history_frames=h, generation_frames=g, history_advance=a,
                           raw_future_frames=g,
                           future_metric_scope="generation_including_endpoint_holds",
                           global_batch=opts["batch_size"],
                           **sampling_log_values(
                               corpus, allocation, length, core_length,
                               plan_metadata,
                           ))
                trace.write(json.dumps(dict(step=step, **row))+"\n")
                trace.flush()
                if logger:
                    logger.log(root_cloud_metrics(row), step=step)
            if step % opts["checkpoint_every"] == 0 and step < opts["steps"]:
                save(step)
        save(opts["steps"])
    finally:
        if trace:
            trace.close()
        if logger:
            logger.finish()
    return output/f"step-{opts['steps']:07d}.pt"
