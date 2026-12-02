"""Independent Body training and rolling-window GPU request construction."""

from dataclasses import fields
import math

import torch
from torch import nn

from .data import training_request
from .diffusion import Diffusion
from .features import root_conditions
from .generator import Branch, Request
from .joint_motion import decode_joints
from .local_motion import canonicalize, heading, heading_matrix
from .root_stage import (
    apply_root_condition_contract,
    canonicalize_reference_root,
    validate_time_contract,
)


def _rows(request, index):
    """Select batch rows while retaining the complete Request interface."""
    return Request(**{
        field.name: getattr(request, field.name).index_select(0, index)
        for field in fields(Request)
    })


def _sample_rows(sample, index):
    """Select every batch-aligned tensor in a sample dictionary."""
    count = sample["q"].shape[0]
    return {
        key: value.index_select(0, index)
        if isinstance(value, torch.Tensor) and value.ndim and value.shape[0] == count
        else value
        for key, value in sample.items()
    }


def _selection_count(batch_size, probability, step):
    """A fixed GPU randperm size determined only by batch shape and step."""
    if not 0 <= probability <= 1:
        raise ValueError("predicted_probability must be in [0,1]")
    scaled = batch_size*probability
    count = int(math.floor(scaled))
    if scaled-count > 1e-12 and int(step) % 2:
        count += 1
    return min(batch_size, max(0, count))


def sample_body_time(batch_size, diffusion_steps, geometry_max_time, device, step=0):
    """Uniform timestep marginals, with a known-size low-noise geometry subset.

    Stratify low/high noise on-device. Fractional counts rotate across steps;
    indices are known in advance, without boolean compaction/host synchronization.
    """
    low = geometry_max_time+1
    count = ((step+1)*batch_size*low//diffusion_steps
             - step*batch_size*low//diffusion_steps)
    order = torch.randperm(batch_size, device=device)
    time = torch.empty(batch_size, device=device, dtype=torch.long)
    time.index_copy_(0, order[:count], torch.randint(low, (count,), device=device))
    if count < batch_size:
        time.index_copy_(0, order[count:], torch.randint(low, diffusion_steps,
                                                        (batch_size-count,), device=device))
    return time, order[:count]


def _root_from_pose(position, rotation):
    """Physical Root [xyz,cos,sin] from root position and joint-local heading."""
    angle = heading(rotation[..., 0, :, :])
    return torch.cat((position[..., 0, :3], angle.cos()[..., None],
                      angle.sin()[..., None]), -1)


def _reference_history(sample, key, actual, advance, history):
    source = sample.get(key, actual)
    if source.shape[1] == sample["q"].shape[1]:
        return source[:, advance:advance+history].clone()
    if source.shape[1] >= history:
        return source[:, :history].clone()
    raise ValueError(f"{key} does not contain a complete history")


def _root_condition(request, root_path, stats, config):
    root_path = root_path.detach()
    if root_path.shape[1] != request.generation_valid.shape[1]:
        raise ValueError("Physical Root path must match generation_valid")
    root = torch.cat((
        stats.root.denormalize(request.history_root.detach()),
        root_path,
    ), 1)
    lengths = request.history_valid.sum(1) + request.generation_valid.sum(1)
    return stats.condition.normalize(root_conditions(
        root, config.fps, lengths, local=True
    ))


class BodyPredictor(nn.Module):
    """Trainable Body diffusion over a frozen Root, Tokenizer and statistics."""

    def __init__(self, config, tokenizer, root_model, stats):
        super().__init__()
        if not config.local:
            raise ValueError("BodyPredictor requires joint_local_v2")
        config.validate_tokenizer(tokenizer.config)
        self.config = config
        self.body = Branch(config, body=True)
        self.tokenizer = tokenizer.freeze()
        self.root_model = root_model
        self.stats = stats
        self.diffusion = Diffusion(config.diffusion_steps)
        self.root_model.eval().requires_grad_(False)
        self.tokenizer.eval().requires_grad_(False)

    def train(self, mode=True):
        super().train(mode)
        self.tokenizer.eval()
        self.root_model.eval()
        return self

    @torch.no_grad()
    def root_condition(self, request, root_path):
        return _root_condition(request, root_path, self.stats, self.config)

    def forward(self, request, target_latent, root_path, time=None, noise=None):
        """Predict a standardized clean latent and decode the complete future."""
        root_path = root_path.detach()
        condition = self.root_condition(request, root_path)
        memory = self.body.terrain(request.erp)
        if time is None:
            time = torch.randint(
                self.config.diffusion_steps,
                (root_path.shape[0],),
                device=root_path.device,
            )
        noisy = self.diffusion.noise(
            target_latent.detach(),
            time,
            None if noise is None else noise.detach(),
        )
        latent = self.body(request, memory, condition, noisy, time)
        return latent, self.decode(request, root_path, latent, condition=condition)

    def decode(self, request, root_path, latent, condition=None, decode_frames=None):
        """Decode all future latent blocks or a positive four-frame prefix."""
        history_frames = request.history_root.shape[1]
        generation_frames = request.generation_valid.shape[1]
        if decode_frames is None:
            decode_frames = generation_frames
        if (decode_frames < 4 or decode_frames % self.config.patch
                or decode_frames > generation_frames):
            raise ValueError("decode_frames must be a positive multiple of 4 prefix")
        if condition is None:
            condition = self.root_condition(request, root_path)
        latent_frames = decode_frames // self.config.patch
        latent = latent[:, :latent_frames]
        all_latent = torch.cat((request.history_latent, latent), 1)
        all_valid = torch.cat((
            request.history_valid,
            request.generation_valid[:, :decode_frames],
        ), 1)
        # Causal decoding means this value equals the corresponding prefix of
        # a full decode. The condition was nevertheless built from the whole path.
        decoded = self.tokenizer.decode(
            all_latent,
            condition[:, :history_frames+decode_frames],
            all_valid,
            standardized=True,
        )
        return decoded[:, history_frames:]

    @torch.no_grad()
    def generate(self, request, steps=4, noise=None, root_path=None,
                 decode_frames=None):
        """Run Body-only DDIM after obtaining the executed Root path exactly once."""
        if root_path is None:
            _, root_path = self.root_model.generate(request)
        else:
            root_path = root_path.detach()
        root_path = root_path.detach()
        condition = self.root_condition(request, root_path)
        memory = self.body.terrain(request.erp)
        generation_frames = request.generation_valid.shape[1]
        shape = (root_path.shape[0], generation_frames//self.config.patch,
                 self.config.latent_dim)
        latent = (torch.randn(shape, device=root_path.device)
                  if noise is None else noise.detach().clone())
        schedule = self.diffusion.schedule(steps)
        was_training = self.body.training
        self.body.eval()
        try:
            for index, time in enumerate(schedule):
                times = torch.full(
                    (latent.shape[0],), time,
                    device=latent.device, dtype=torch.long,
                )
                clean = self.body(request, memory, condition, latent, times)
                previous = schedule[index+1] if index+1 < len(schedule) else -1
                latent = self.diffusion.ddim(latent, clean, time, previous)
            decoded = self.decode(
                request, root_path, latent, condition=condition,
                decode_frames=decode_frames,
            )
        finally:
            self.body.train(was_training)
        return self.stats.root.normalize(root_path), latent, decoded


@torch.no_grad()
def prepare_body_request(sample, history, generation, tokenizer, stats, config,
                         spatial_drop=.1, start_anchor="measured_history"):
    """Build a causal Body request anchored on the final four measured frames."""
    if not config.local:
        raise ValueError("prepare_body_request requires joint_local_v2")
    validate_time_contract(history, generation, patch=config.patch)
    request, batch = training_request(
        sample, history, generation, tokenizer, stats, config, spatial_drop
    )
    future_position = sample["position"][:, history:history+generation]
    future_rotation = sample["rotation"][:, history:history+generation]
    physical_root = _root_from_pose(future_position, future_rotation)
    batch["root"] = physical_root
    batch["history_rotation"] = sample["rotation"][:, :history, 0]
    batch["reference_history_q"] = sample.get(
        "reference_history_q", sample["q"][:, :history]
    )
    batch["reference_history_rotation"] = sample.get(
        "reference_history_rotation", sample["rotation"][:, :history, 0]
    )
    batch["reference_history_root"] = sample.get(
        "reference_history_root",
        _root_from_pose(
            sample["position"][:, :history],
            sample["rotation"][:, :history],
        ),
    )

    known, conditions = apply_root_condition_contract(
        request.known, request.conditions, stats.root.normalize(physical_root),
        start_anchor, generation_length=generation, patch=config.patch,
    )
    request = Request(**{
        field.name: (
            conditions if field.name == "conditions"
            else known if field.name == "known"
            else getattr(request, field.name)
        )
        for field in fields(Request)
    })
    batch["recovery_weight"] = torch.ones(
        generation, device=physical_root.device, dtype=torch.float32
    )[None].expand(physical_root.shape[0], -1)
    return request, batch


@torch.no_grad()
def choose_root_path(model, request, truth_path, predicted_probability=.5, step=0):
    """Replace a fixed GPU-selected subset with frozen-Root executed predictions."""
    truth_path = truth_path.detach()
    count = _selection_count(
        truth_path.shape[0], predicted_probability, step
    )
    index = torch.randperm(truth_path.shape[0], device=truth_path.device)[:count]
    mask = torch.zeros(
        truth_path.shape[0], dtype=torch.bool, device=truth_path.device
    )
    mask.index_fill_(0, index, True)
    physical = truth_path.clone()
    if count:
        _, predicted = model.root_model.generate(_rows(request, index))
        physical.index_copy_(0, index, predicted)
    return physical, mask


@torch.no_grad()
def mix_generated_history(model, sample, history, generation, advance, skeleton,
                          observer, probability=.5, steps=4, step=0):
    """Advance one window, replacing a GPU subset's history with generated poses."""
    if (history < 4 or history % model.config.patch or generation < 4
            or generation % model.config.patch):
        raise ValueError("History and generation must contain complete four-frame blocks")
    if (advance < 4 or advance % model.config.patch
            or advance >= generation-model.config.patch):
        raise ValueError("Advance must be a four-frame prefix before the final Root block")
    total_frames = sample["q"].shape[1]
    if total_frames < history+advance+generation:
        raise ValueError("Sample lacks history, advance and generation frames")
    for key in ("next_erp", "next_capture_time"):
        if key not in sample:
            raise ValueError(f"Sample requires {key}")

    count = _selection_count(sample["q"].shape[0], probability, step)
    index = torch.randperm(sample["q"].shape[0], device=sample["q"].device)[:count]
    mask = torch.zeros(
        sample["q"].shape[0], dtype=torch.bool, device=sample["q"].device
    )
    mask.index_fill_(0, index, True)

    current = {}
    for key, value in sample.items():
        if (isinstance(value, torch.Tensor) and value.ndim >= 2
                and value.shape[0] == sample["q"].shape[0]
                and value.shape[1] == total_frames):
            current[key] = value[:, advance:].clone()
        else:
            current[key] = value
    current["reference_history_q"] = _reference_history(
        sample, "reference_history_q", sample["q"], advance, history
    )
    current["reference_history_rotation"] = _reference_history(
        sample, "reference_history_rotation", sample["rotation"][:, :, 0], advance, history
    )
    current["erp"] = sample["next_erp"].clone()
    reference_position = current["position"][:, :history].clone()
    reference_rotation = current["rotation"][:, :history].clone()

    if count:
        selected = _sample_rows(sample, index)
        seed_request, _ = prepare_body_request(
            selected, history, generation,
            model.tokenizer, model.stats, model.config,
        )
        _, root_path = model.root_model.generate(seed_request)
        _, _, decoded = model.generate(
            seed_request, steps=steps, root_path=root_path,
            decode_frames=advance,
        )
        motion = decode_joints(
            decoded, root_path[:, :advance], model.stats, skeleton
        )
        prefix = {
            "q": torch.cat((selected["q"][:, :history], motion.joint_pos), 1),
            "position": torch.cat(
                (selected["position"][:, :history], motion.position), 1
            ),
            "rotation": torch.cat(
                (selected["rotation"][:, :history], motion.rotation), 1
            ),
        }
        state = {
            key: selected[key]
            for key in ("origin", "yaw", "scene_id")
        }
        support_height, support_id = observer.support(prefix, state)
        expected = (prefix["q"].shape[0], history+advance)
        if (support_height.shape[:2] != expected
                or support_id.shape[:2] != expected):
            raise ValueError("observer.support must return [B,H+A,4]")

        shifted = slice(advance, advance+history)
        current["q"][:, :history].index_copy_(
            0, index, prefix["q"][:, shifted]
        )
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

        cached_next = selected["next_erp"]
        observation = observer.rescan(
            prefix, state, selected["next_capture_time"], cached_next,
            history=history, augment=True,
        )
        if observation.shape != cached_next.shape:
            raise ValueError("observer.rescan must return [B,2,40,40]")
        current["erp"].index_copy_(0, index, observation)

    # References remain measured/original even when the model history changes.
    local_yaw = heading_matrix(-heading(current["rotation"][:, 0, 0]))
    current["reference_history_rotation"] = (
        local_yaw[:, None] @ current["reference_history_rotation"]
    )
    current["reference_history_root"] = canonicalize_reference_root(
        reference_position, reference_rotation, current
    )
    current = canonicalize(current)
    return current, mask
