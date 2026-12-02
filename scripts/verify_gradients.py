"""GPU2: compare global gradients and AdamAtan2 updates with DDP 5+4, micro4.

Launch directly with torch.distributed.run --standalone --nproc_per_node=2.
This script intentionally does not launch processes or run on CPU.
AdamAtan2's first update depends on gradient sign, with no epsilon. Near-zero
FP32 gradient sign changes can produce different first updates; report these
separately from gradient-scaling errors instead of claiming bitwise equality.
"""

import argparse
from dataclasses import asdict, fields
from datetime import timedelta
import json
import math
import os
from pathlib import Path

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
import yaml

from adam_atan2_pytorch import AdamAtan2
from md_pmg.config import LossConfig, ModelConfig
from md_pmg.data import Corpus, features, training_request
from md_pmg.features import root_conditions
from md_pmg.generator import Generator, Request
from md_pmg.geometry import RobotSurface
from md_pmg.losses import generator_loss, tokenizer_loss
from md_pmg.skeleton import Skeleton
from md_pmg.training import load_tokenizer


GLOBAL_BATCH, MICROBATCH, HISTORY, GENERATION = 9, 4, 8, 12
SEED = 20261020
LEARNING_RATE = 2e-5


def _slice_request(request, index):
    return Request(**{field.name: getattr(request, field.name)[index]
                      for field in fields(request)})


def _slice_value(value, index):
    if torch.is_tensor(value):
        return value[index]
    return tuple(_slice_value(item, index) for item in value)


def _slice_batch(batch, index):
    return {key: _slice_value(value, index) for key, value in batch.items()}


def _make_inputs(cache, device, tokenizer, stats, config):
    generator = torch.Generator(device="cpu").manual_seed(SEED)
    frames = HISTORY+GENERATION
    torch.manual_seed(SEED)
    corpus = Corpus(cache, device, progress=False)
    sample = corpus.sample(GLOBAL_BATCH, frames, HISTORY, augment=False)
    request, batch = training_request(sample, HISTORY, GENERATION, tokenizer, stats, config)
    time = torch.arange(GLOBAL_BATCH, device=device) % config.diffusion_steps
    noise = torch.randn(GLOBAL_BATCH, GENERATION//4, config.latent_dim,
                        generator=generator).to(device)
    return request, batch, time, noise, sample, corpus.scene


def _loss(model, request, batch, time, noise, index, stats, skeleton, scene, surface,
          weights, config):
    local_request = _slice_request(request, index)
    local_batch = _slice_batch(batch, index)
    pred_root, pred_latent, decoded = model(local_request, local_batch["latent"],
                                            time=time[index], noise=noise[index])
    return generator_loss(pred_root, pred_latent, decoded, local_batch, local_request,
                          stats, skeleton, scene, surface, weights, config.fps, step=1000)


def _gradient_errors(model, expected):
    maximum, squared_error, squared_reference = 0., 0., 0.
    for name, parameter in model.named_parameters():
        if name not in expected:
            continue
        gradient = parameter.grad.detach()
        reference = expected[name].to(gradient)
        difference = gradient-reference
        maximum = max(maximum, float(difference.abs().max()))
        squared_error += float(difference.double().square().sum())
        squared_reference += float(reference.double().square().sum())
    return maximum, (squared_error/max(squared_reference, 1e-30))**.5


def _update_details(model, reference_state, reference_gradient, norm):
    details = []
    inverse_clip = max(float(norm)+1e-6, 1.)
    gradient_peak = max(float(value.abs().max()) for value in reference_gradient.values())
    threshold = gradient_peak*1e-4
    stable_max = 0.
    sign_changes, elements = 0, 0
    for name, parameter in model.named_parameters():
        if name not in reference_gradient:
            continue
        error = (parameter.detach()-reference_state[name]).abs().flatten()
        reference = reference_gradient[name].flatten().to(parameter.device)
        distributed = parameter.grad.flatten()*inverse_clip
        stable = torch.maximum(reference.abs(), distributed.abs()) >= threshold
        stable_max = max(stable_max, float(torch.where(stable, error, 0.).max()))
        sign_changes += int((reference.sign() != distributed.sign()).sum())
        elements += reference.numel()
        magnitude, index = error.max(0)
        if float(magnitude) > 2e-6:
            index = int(index)
            details.append(dict(parameter=name, index=index, weight_error=float(magnitude),
                                reference_raw_gradient=float(reference_gradient[name].flatten()[index]),
                                distributed_raw_gradient=float(parameter.grad.flatten()[index])*inverse_clip))
    return dict(
        substantial_gradient_threshold=threshold,
        substantial_gradient_parameter_max_error=stable_max,
        gradient_sign_changes=sign_changes, gradient_elements=elements,
        first_step_sign_flip_bound=2*LEARNING_RATE*1.27*math.pi/4,
        largest_differences=sorted(details, key=lambda row: -row["weight_error"])[:10],
    )


def _check_update(maximum, diagnostics):
    # The original optimizer is unchanged. Check updates with substantial
    # gradients strictly; near-zero sign flips have a known first-step bound.
    return (diagnostics["substantial_gradient_parameter_max_error"] <= 2e-6
            and maximum <= diagnostics["first_step_sign_flip_bound"]+5e-7)


def _verify_tokenizer(checkpoint, sample, config, weights, skeleton, device, rank):
    model, stats, _ = load_tokenizer(checkpoint, device)
    reference, _, _ = load_tokenizer(checkpoint, device)
    root, body = features(sample, config)
    valid = torch.ones(body.shape[:2], dtype=torch.bool, device=device)
    condition = stats.condition.normalize(root_conditions(root, config.fps))

    def loss_for(network, index):
        decoded, _, _ = network(stats.body.normalize(body[index]), condition[index], valid[index])
        return tokenizer_loss(decoded, condition[index], body[index], root[index],
                              sample["support_id"][index], valid[index], stats,
                              skeleton, weights, config.fps, target_q=sample["q"][index])[0]

    ddp = DDP(model, device_ids=[device.index], broadcast_buffers=False)
    optimizer = AdamAtan2(model.parameters(), lr=LEARNING_RATE)
    reference_optimizer = AdamAtan2(reference.parameters(), lr=LEARNING_RATE)
    if rank == 0:
        baseline = loss_for(reference, slice(None))
        baseline.backward()
        gradients = {name: p.grad.detach().cpu().clone()
                     for name, p in reference.named_parameters() if p.grad is not None}
        torch.nn.utils.clip_grad_norm_(reference.parameters(), 1.)
        reference_optimizer.step()
    ranges = [(0, 4), (4, 5)] if rank == 0 else [(5, 9)]
    total = torch.zeros((), device=device)
    for begin, end in ranges:
        with ddp.no_sync() if end != ranges[-1][1] else torch.enable_grad():
            loss = loss_for(ddp, slice(begin, end))
            (loss*(end-begin)*2/GLOBAL_BATCH).backward()
        total += loss.detach()*(end-begin)/GLOBAL_BATCH
    dist.all_reduce(total)
    error = _gradient_errors(model, gradients) if rank == 0 else (0., 0.)
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
    optimizer.step()
    report = None
    if rank == 0:
        update_error = max(float((p-reference.state_dict()[name]).abs().max())
                           for name, p in model.state_dict().items() if p.is_floating_point())
        report = dict(reference_loss=float(baseline), distributed_loss=float(total),
                      raw_gradient_max_abs_error=error[0], raw_gradient_relative_l2_error=error[1],
                      parameter_max_abs_error=update_error,
                      update_diagnostics=_update_details(model, reference.state_dict(), gradients, norm))
    dist.barrier()
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tokenizer-checkpoint", required=True)
    parser.add_argument("--cache", required=True)
    parser.add_argument("--urdf", required=True)
    parser.add_argument("--config", default=None)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    if int(os.environ.get("WORLD_SIZE", 1)) != 2:
        raise ValueError("verify_gradients.py must be launched with exactly two ranks")
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    torch.use_deterministic_algorithms(True)
    rank, local = int(os.environ["RANK"]), int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local)
    dist.init_process_group("nccl", timeout=timedelta(minutes=30))
    device = torch.device(f"cuda:{local}")
    project = Path(__file__).resolve().parents[1]
    settings = yaml.safe_load(Path(args.config or project/"configs"/"generator.yaml").read_text())
    config = ModelConfig.from_dict(settings["model"])
    weights = LossConfig(**settings.get("loss", {}))
    skeleton = Skeleton(args.urdf).to(device)
    surface = RobotSurface(skeleton).to(device)
    tokenizer, stats, tokenizer_config = load_tokenizer(args.tokenizer_checkpoint, device)
    token_keys = ("tokenizer", "fps", "patch", "latent_dim", "levels",
                  "contact_distance", "contact_speed", "decoder_representation")
    if any(asdict(tokenizer_config)[key] != asdict(config)[key] for key in token_keys):
        raise ValueError("Generator and Tokenizer contracts differ")
    request, batch, time, noise, sample, scene = _make_inputs(
        args.cache, device, tokenizer, stats, config)
    tokenizer_report = _verify_tokenizer(
        args.tokenizer_checkpoint, sample, config, weights, skeleton, device, rank)
    torch.manual_seed(SEED)
    model = Generator(config, tokenizer, stats).to(device)
    optimizer = AdamAtan2((p for p in model.parameters() if p.requires_grad), lr=LEARNING_RATE)
    reference = reference_optimizer = None
    if rank == 0:
        reference_tokenizer, reference_stats, _ = load_tokenizer(args.tokenizer_checkpoint, device)
        torch.manual_seed(SEED)
        reference = Generator(config, reference_tokenizer, reference_stats).to(device)
        reference_optimizer = AdamAtan2(
            (p for p in reference.parameters() if p.requires_grad), lr=LEARNING_RATE)
    ddp = DDP(model, device_ids=[local], broadcast_buffers=False)

    reference_gradient = reference_loss = reference_update = None
    if rank == 0:
        reference_optimizer.zero_grad(set_to_none=True)
        loss, terms = _loss(reference, request, batch, time, noise,
                        slice(0, GLOBAL_BATCH), reference_stats, skeleton, scene, surface,
                        weights, config)
        loss.backward()
        reference_terms = {key: float(value) for key, value in terms.items()}
        reference_gradient = {name: parameter.grad.detach().cpu().clone()
                              for name, parameter in reference.named_parameters()
                              if parameter.requires_grad and parameter.grad is not None}
        torch.nn.utils.clip_grad_norm_(reference.parameters(), 1.)
        reference_loss = float(loss.detach())
        reference_optimizer.step()
        reference_update = {name: value.detach().clone()
                            for name, value in reference.state_dict().items()}

    optimizer.zero_grad(set_to_none=True)
    local_ranges = ([(0, 4), (4, 5)] if rank == 0 else [(5, 9)])
    local_loss = torch.zeros((), device=device)
    for begin, end in local_ranges:
        sync = ddp.no_sync() if end != local_ranges[-1][1] else torch.enable_grad()
        with sync:
            loss, _ = _loss(ddp, request, batch, time, noise, slice(begin, end),
                            stats, skeleton, scene, surface, weights, config)
            (loss*(end-begin)*2/GLOBAL_BATCH).backward()
        local_loss += loss.detach()*(end-begin)/GLOBAL_BATCH
    dist.all_reduce(local_loss)
    gradient_errors = _gradient_errors(model, reference_gradient) if rank == 0 else (0., 0.)
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
    optimizer.step()

    if rank == 0:
        gradient_difference, gradient_relative_error = gradient_errors
        parameter_difference = max(
            float((value-reference_update[name]).abs().max())
            for name, value in model.state_dict().items()
            if value.is_floating_point()
        )
        tokenizer_exact = all(
            torch.equal(value, model.tokenizer.state_dict()[name])
            for name, value in reference.tokenizer.state_dict().items()
        )
        report = dict(
            world_size=2, global_batch=GLOBAL_BATCH, local_batches=[5, 4], microbatch=MICROBATCH,
            accumulation_counts=[2, 1], reference_batch=GLOBAL_BATCH,
            same_samples_and_noise=True,
            reference_loss=reference_loss, distributed_loss=float(local_loss),
            loss_difference=abs(reference_loss-float(local_loss)),
            max_gradient_abs_difference=gradient_difference,
            raw_gradient_relative_l2_error=gradient_relative_error,
            max_parameter_abs_difference=parameter_difference,
            frozen_tokenizer_exact=tokenizer_exact,
            tokenizer=tokenizer_report, generator_loss_terms=reference_terms,
            update_diagnostics=_update_details(model, reference_update, reference_gradient, norm),
            device=torch.cuda.get_device_name(),
        )
        output = Path(args.output)
        output.mkdir(parents=True, exist_ok=True)
        (output/"gradient-comparison.json").write_text(json.dumps(report, indent=2))
        print(json.dumps(report, indent=2))
    dist.barrier()
    if rank == 0:
        if gradient_relative_error > 1e-4 or not _check_update(
                parameter_difference, report["update_diagnostics"]):
            raise AssertionError("DDP and single-global generator updates differ")
        if abs(reference_loss-float(local_loss)) > 5e-5*max(1., abs(reference_loss)) or not tokenizer_exact:
            raise AssertionError("DDP and single-global losses or frozen Tokenizer differ")
        if (tokenizer_report["raw_gradient_relative_l2_error"] > 1e-4
                or not _check_update(tokenizer_report["parameter_max_abs_error"],
                                     tokenizer_report["update_diagnostics"])):
            raise AssertionError("DDP and single-global Tokenizer updates differ")


if __name__ == "__main__":
    try:
        main()
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()
