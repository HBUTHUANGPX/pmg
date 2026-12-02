"""Body-only training with fixed Tokenizer/Root and on-device history recovery."""

from contextlib import nullcontext
from dataclasses import asdict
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
from tqdm import trange
import yaml

from .config import ModelConfig
from .data import Corpus, sha256
from .local_motion import canonicalize
from .root_stage import (
    TOKENIZER_MAX_FRAMES,
    RootPredictor,
    allocate_corpus,
    configure_corpus_sampling,
    future_frame_choices,
    recovery_reference_weight,
    sampling_log_values,
    root_cloud_metrics,
    time_pairs,
)
from .skeleton import Skeleton, JOINT_NAMES


def load_body_base(config, tokenizer_path, root_path, device, urdf_hash):
    """Load exact frozen dependencies before constructing a fresh Body branch."""
    from .training import load_tokenizer
    from .body_model import BodyPredictor
    tokenizer, stats, token_config = load_tokenizer(tokenizer_path, device, urdf_hash)
    config.validate_tokenizer(token_config)
    token_hash = sha256(tokenizer_path)
    saved = torch.load(root_path, map_location="cpu", weights_only=False)
    root_config = ModelConfig.from_checkpoint(saved["model_config"])
    config.validate_tokenizer(root_config)
    if saved["stage"] != "root" or saved["joint_names"] != JOINT_NAMES:
        raise ValueError("Body requires an independent RXP2 Root checkpoint")
    if saved["tokenizer_sha256"] != token_hash:
        raise ValueError("Root was trained with a different Tokenizer checkpoint")
    if saved["urdf_sha256"] != urdf_hash or root_config.root != config.root:
        raise ValueError("Frozen Root URDF or network differs from Body configuration")
    root = RootPredictor(config, tokenizer, stats).to(device)
    root.load_state_dict(saved["model"])
    model = BodyPredictor(config, tokenizer, root, stats).to(device)
    return model, dict(tokenizer_sha256=token_hash, root_sha256=sha256(root_path),
                       root_step=saved["step"],
                       root_training_contract=saved.get("training_contract"))


def train_body(settings, resume=None):
    from adam_atan2_pytorch import AdamAtan2
    from .body_model import prepare_body_request, choose_root_path, mix_generated_history, sample_body_time
    from .body_losses import BodyLossConfig, body_loss
    from .geometry import RobotSurface
    from .training import _distributed, _start_logger, _atomic_torch_save

    rank, world, local = _distributed()
    opts = settings["train"]
    device = torch.device(f"cuda:{local}" if world > 1 else opts["device"])
    if device.type == "cuda":
        device = torch.device("cuda", device.index or 0)
        torch.cuda.set_device(device)
    torch.set_num_threads(opts.get("cpu_threads", 2))
    torch.manual_seed(opts["seed"])
    # Warp compiles concurrently on every rank; never share its PCH directory.
    os.environ["WARP_CACHE_PATH"] = str(Path(settings["output"])/"warp-cache"/f"rank-{rank}")
    config = ModelConfig.from_dict(settings["model"])
    weights = BodyLossConfig(**settings.get("loss", {}))
    if not 0 <= weights.geometry_max_time < config.diffusion_steps:
        raise ValueError("geometry_max_time must select valid diffusion timesteps")
    output = Path(settings["output"])
    output.mkdir(parents=True, exist_ok=True)
    corpus = Corpus(settings["cache"], device, rank=rank, world=world,
                    progress=rank == 0, raycast=opts["generated_history_probability"] > 0)
    configure_corpus_sampling(corpus, opts)
    corpus.validate_length(opts["max_frames"])
    choices = time_pairs(opts, patch=config.patch)
    amax = max(opts["history_advances"])
    if amax >= min(g for _, g in choices)-4:
        raise ValueError("History advance must fit the generated free segment")
    if any(n < 4 or n % config.patch for n in opts["history_advances"]):
        raise ValueError("Body advances must contain complete four-frame blocks")
    for history, generation in choices:
        if history+generation+amax > opts["max_frames"]:
            raise ValueError(
                "Each Body (history, generation) pair must fit the longest "
                "generated-history advance inside max_frames"
            )
    skeleton = Skeleton(settings["urdf"]).to(device)
    urdf_hash = sha256(skeleton.urdf)
    if urdf_hash != corpus.manifest["urdf_sha256"]:
        raise ValueError("Body URDF differs from cached FK")
    raw, provenance = load_body_base(config, settings["tokenizer_checkpoint"],
                                     settings["root_checkpoint"], device, urdf_hash)
    start_anchor = opts.get("start_anchor", "measured_history")
    if opts.get("require_root_start_anchor"):
        root_contract = provenance.get("root_training_contract") or {}
        if root_contract.get("start_anchor") != start_anchor:
            raise ValueError(
                "Selected Root checkpoint does not advertise the required "
                f"start-anchor contract ({start_anchor})"
            )
    stats = raw.stats
    optimizer = AdamAtan2(raw.body.parameters(), lr=opts["learning_rate"])
    manifest_hash = sha256(Path(settings["cache"])/"manifest.json")
    saved = torch.load(resume, map_location="cpu", weights_only=False) if resume else None
    start = 0
    if saved:
        if (saved["stage"] != "body" or saved["model_config"] != asdict(config)
                or saved["manifest_sha256"] != manifest_hash
                or any(saved.get(k) != v for k, v in provenance.items())):
            raise ValueError("Body resume dependencies/model/cache differ")
        saved_contract = saved.get("training_contract", {})
        if saved_contract.get("start_anchor", "legacy_first_and_last") != start_anchor:
            raise ValueError(
                "Body checkpoint training start-anchor contract differs; "
                "start a fresh Body run instead of relabeling old weights"
            )
        raw.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        start = saved["step"]
    model = DDP(raw, device_ids=[local], broadcast_buffers=False) if world > 1 else raw
    raw.train()
    surface = RobotSurface(skeleton).to(device) if weights.penetration else None
    observer = None
    if opts["generated_history_probability"] > 0:
        from .body_observation import BodyObservation
        observer = BodyObservation(
            corpus.ray_scenes, skeleton, settings["urdf"], device
        )
        observer.validate_cache(corpus.observation_contract, corpus.manifest["erp_view"])
    run_id = opts.get("swanlab_run_id") or (saved or {}).get("swanlab_run_id")
    logger, run_id = _start_logger(opts, settings, output, resume, run_id, rank, world)
    rng = random.Random(opts["seed"]+start)
    torch.manual_seed(opts["seed"]+rank+start)
    if saved:
        if len(saved["rng"]) != world:
            raise ValueError("Exact Body resume requires the original world size")
        state = saved["rng"][rank]
        rng.setstate(state["length"])
        torch.random.set_rng_state(state["cpu"])
        if device.type == "cuda":
            torch.cuda.set_rng_state(state["cuda"], device)
    if rank == 0:
        (output/"config.yaml").write_text(yaml.safe_dump(settings, sort_keys=False))
        (output/"allocation.json").write_text(json.dumps(dict(
            frames_per_rank=corpus.allocation, global_batch=opts["batch_size"], world_size=world)))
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
            _atomic_torch_save(dict(stage="body", step=step, model=raw.state_dict(),
                statistics=stats.state_dict(), model_config=asdict(config),
                optimizer=optimizer.state_dict(), settings=settings, urdf_sha256=urdf_hash,
                joint_names=JOINT_NAMES, manifest_sha256=manifest_hash, rng=states,
                training_contract=dict(
                    start_anchor=start_anchor,
                    time_pairs=[list(pair) for pair in choices],
                    history_advances=list(opts["history_advances"]),
                    generated_history_probability=opts["generated_history_probability"],
                    generated_history_warmup_steps=int(opts.get(
                        "generated_history_warmup_steps", opts.get("warmup_steps", 0))),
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
                    root_trains_first=True,
                    tokenizer_max_frames=TOKENIZER_MAX_FRAMES,
                ),
                swanlab_run_id=run_id, **provenance), output/f"step-{step:07d}.pt")
        if world > 1:
            dist.barrier(device_ids=[local])

    try:
        recovery_warmup = int(opts.get(
            "generated_history_warmup_steps", opts.get("warmup_steps", 0)
        ))
        for step in trange(start+1, opts["steps"]+1, desc="Train Body only", disable=rank != 0, mininterval=2.):
            h, g = rng.choice(choices)
            a = (rng.choice(opts["history_advances"])
                 if observer is not None and step > recovery_warmup else 0)
            configured_future = (
                opts.get(
                    "future_condition_lengths",
                    opts.get("future_frames", opts.get("future_condition_frames")),
                )
                is not None
            )
            future_choices = future_frame_choices(
                opts, opts["max_frames"]-h-g-a, config.patch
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
                if count:
                    sample = corpus.sample(size, length, h,
                                           next_history=h+a if observer is not None else None)
                    sample = canonicalize(sample)
                    if observer is not None and a > 0:
                        sample, history_mask = mix_generated_history(
                            raw, sample, h, g, a, skeleton, observer,
                            probability=opts["generated_history_probability"],
                            steps=opts["sample_steps"], step=step)
                    else:
                        history_mask = torch.zeros(size, device=device, dtype=torch.bool)
                    request, batch = prepare_body_request(sample, h, g, raw.tokenizer, stats, config)
                    path, root_mask = choose_root_path(raw, request, batch["root"],
                        predicted_probability=opts["predicted_root_probability"], step=step)
                else:
                    sample = canonicalize(corpus.placeholder(size, h+a+g+f, h))
                    request, batch = prepare_body_request(sample, h, g, raw.tokenizer, stats, config)
                    path = batch["root"]
                    history_mask = torch.zeros(size, device=device, dtype=torch.bool)
                batch["generated_history_mask"] = history_mask
                batch["recovery_weight"] = recovery_reference_weight(
                    g, history_mask, config.patch
                )
                times, geometry_index = sample_body_time(size, config.diffusion_steps,
                    weights.geometry_max_time, device, step=step+begin)
                sync = model.no_sync() if world > 1 and begin+size < count else nullcontext()
                with sync:
                    with torch.autocast(device_type=device.type, dtype=torch.bfloat16,
                        enabled=opts.get("precision", "fp32") == "bf16" and device.type == "cuda"):
                        latent, decoded = model(request, batch["latent"], path, time=times)
                    loss, terms = body_loss(latent, decoded, path, batch, request, stats, skeleton,
                        corpus.scene, surface, weights, config.fps, step, time=times,
                        geometry_index=geometry_index) if count else (
                            latent.sum()*0+decoded.sum()*0, {})
                    (loss*size*world/opts["batch_size"] if count else loss).backward()
                if logged:
                    values = {"loss/total": loss.detach(), **{f"loss/{k}": v.detach() for k, v in terms.items()},
                              "mix/predicted_root_fraction": root_mask.float().mean(),
                              "mix/generated_history_fraction": history_mask.float().mean()}
                    real_future = sample.get("real_frame_mask")
                    real_future = (torch.ones(size, g, dtype=torch.bool, device=device)
                                   if real_future is None else real_future[:, h:h+g].bool())
                    values["data/future_real_fraction"] = real_future.float().mean()
                    values["data/future_padded_fraction"] = (~real_future).float().mean()
                    for key, value in values.items():
                        totals[key] = totals.get(key, 0.)+value*size/count
            norm = nn.utils.clip_grad_norm_(raw.body.parameters(), opts["gradient_clip"])
            optimizer.step()
            if logged:
                totals["gradient_norm"] = norm.detach()
                packed = torch.stack(tuple(totals.values())).float().cpu().tolist()
                if not all(math.isfinite(v) for v in packed):
                    raise FloatingPointError(f"Nonfinite Body metric at step {step}")
                row = {f"train/{k}": v for k, v in zip(totals, packed)}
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
