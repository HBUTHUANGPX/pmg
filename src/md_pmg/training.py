"""Two training stages with resident data, DDP and bounded logging."""

from contextlib import nullcontext
from dataclasses import asdict
import json
import math
import os
from pathlib import Path
import random
import tempfile
import time

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from tqdm import trange
import yaml

from .config import ModelConfig, LossConfig
from .data import Corpus, features, training_request, sha256
from .features import MotionStatistics, root_conditions
from .generator import Generator
from .geometry import RobotSurface
from .losses import tokenizer_loss, generator_loss
from .skeleton import Skeleton, JOINT_NAMES
from .tokenizer import Tokenizer
from .metrics import GENERATOR_NAMES, MOTION_NAMES, fsq_histogram, fsq_summary
from .local_motion import canonicalize, encoder_body, body_pose, endpoints


_TOKENIZER_TERM_NAMES = (
    "reconstruction", "joint", "root_rotation", "fk_position", "fk_rotation",
    "velocity_consistency", "sliding",
)
_GENERATOR_TERM_NAMES = (
    "root", "latent", "body", "goal", "joint", "root_rotation", "fk_position",
    "fk_rotation", "velocity", "acceleration", "velocity_consistency", "sliding",
    "penetration", "heading", "joint_seam",
)
_GENERATOR_RAMPED_TERMS = ("velocity_consistency", "sliding", "penetration")


def _generator_weighted_losses(values, weights, step, latent_dim=64):
    """Apply the generator objective's weights to already reduced local means."""
    fixed_factors = {"root": 20/(20+latent_dim), "latent": latent_dim/(20+latent_dim), "body": 1., "goal": 1.,
                     "reconstruction": 1.}
    ramp = min(1., step/max(weights.auxiliary_warmup, 1))
    weighted = {}
    for name in values:
        factor = fixed_factors[name] if name in fixed_factors else getattr(weights, name)
        if name in _GENERATOR_RAMPED_TERMS:
            factor *= ramp
        weighted[name] = values[name]*factor
    return weighted


def _atomic_torch_save(payload, path):
    """Publish a complete checkpoint without exposing a partial final file."""
    path = Path(path)
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    temporary = Path(temporary)
    try:
        with os.fdopen(fd, "wb") as stream:
            torch.save(payload, stream)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
        directory = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
    except BaseException:
        try:
            temporary.unlink()
        except FileNotFoundError:
            pass
        raise


def _distributed():
    world = int(os.environ.get("WORLD_SIZE", 1))
    rank = int(os.environ.get("RANK", 0))
    local = int(os.environ.get("LOCAL_RANK", 0))
    if world > 1:
        torch.cuda.set_device(local)
        if not dist.is_initialized():
            dist.init_process_group("nccl")
    return rank, world, local


@torch.no_grad()
def fit_statistics(corpus, config, stats, count, batch_size, tokenizer=None, seed=20261020):
    """Streaming FP64 moments; no retained per-window tensor cache."""
    generator_state = torch.random.get_rng_state()
    cuda_state = torch.cuda.get_rng_state() if corpus.device.type == "cuda" else None
    rank = dist.get_rank() if dist.is_initialized() else 0
    if dist.is_initialized():
        world = dist.get_world_size()
    else:
        world = 1
    torch.manual_seed(seed)
    randomizer = random.Random(seed)
    dim = config.latent_dim if tokenizer is not None else (78 if config.local else 421)
    sums = torch.zeros(dim, dtype=torch.float64, device=corpus.device)
    squares, total = torch.zeros_like(sums), sums.new_zeros(())
    global_chunk = batch_size*world
    for start in trange(0, count, global_chunk, desc="Latent stats" if tokenizer else "Motion stats",
                        disable=dist.is_initialized() and dist.get_rank() != 0):
        h, g = randomizer.choice(range(4, 49, 4)), 52
        requested = min(global_chunk, count-start)
        allocation = corpus.allocate(requested, h+g, seed=seed, step=start+1)
        local = allocation[rank]
        for begin in range(0, local, batch_size):
            sample = corpus.sample(min(batch_size, local-begin), h+g, h)
            if config.local:
                sample = canonicalize(sample)
            gh, bh = features(sample, config, 0, h)
            gf, bf = features(sample, config, h)
            root, body = torch.cat((gh, gf), 1), torch.cat((bh, bf), 1)
            if tokenizer is None:
                condition = root_conditions(root, config.fps, local=config.local)
                if config.local:
                    values = torch.cat((root, condition, body_pose(body, sample["q"]),
                                        endpoints(sample["position"], sample["rotation"])), -1)
                else:
                    values = torch.cat((root, condition, body, sample["q"]), -1)
            else:
                valid = torch.ones(body.shape[:2], device=corpus.device, dtype=torch.bool)
                values = tokenizer.encode(encoder_body(body, sample["q"], stats), valid, standardized=False)
            values = values.reshape(-1, dim).double()
            sums += values.sum(0)
            squares += values.square().sum(0)
            total += values.shape[0]
    if dist.is_initialized():
        for value in (sums, squares, total):
            dist.all_reduce(value)
    mean = sums/total
    variance = (squares/total-mean.square()).clamp_min(0)
    if tokenizer is None:
        sections = ((stats.root, slice(0, 5)), (stats.condition, slice(5, 9)),
                    (stats.pose, slice(9, 42)), (stats.joint, slice(9, 36)),
                    (stats.endpoints, slice(42, 78))) if config.local else (
                    (stats.root, slice(0, 5)), (stats.condition, slice(5, 9)),
                    (stats.body, slice(9, 394)), (stats.joint, slice(394, 421)))
        for module, section in sections:
            module.mean.copy_(mean[section])
            module.variance.copy_(variance[section])
    else:
        tokenizer.latent_stats.mean.copy_(mean)
        tokenizer.latent_stats.variance.copy_(variance)
        tokenizer.latent_stats_ready.fill_(True)
    torch.random.set_rng_state(generator_state)
    if cuda_state is not None:
        torch.cuda.set_rng_state(cuda_state)


def load_tokenizer(path, device, urdf_sha256=None):
    saved = torch.load(path, map_location="cpu", weights_only=False)
    config = ModelConfig.from_checkpoint(saved["model_config"])
    if saved.get("joint_names") != JOINT_NAMES:
        raise ValueError("Tokenizer checkpoint joint order differs from RXP2")
    if urdf_sha256 is not None and saved.get("urdf_sha256") != urdf_sha256:
        raise ValueError("Tokenizer checkpoint URDF differs from training cache")
    tokenizer = Tokenizer(config).to(device)
    tokenizer.load_state_dict(saved["model"])
    stats = MotionStatistics(config).to(device)
    stats.load_state_dict(saved["statistics"])
    if not bool(tokenizer.latent_stats_ready):
        raise ValueError("Tokenizer checkpoint has no frozen-weight latent statistics")
    return tokenizer, stats, config


def _start_logger(opts, settings, output, resume, run_id, rank, world):
    """Refresh cloud auth per stage; all ranks agree before any backward call."""
    logger = None
    failure = [None]
    if rank == 0 and opts.get("swanlab", False):
        try:
            import swanlab
            mode = opts.get("swanlab_mode", "cloud")
            if mode == "cloud":
                swanlab.login(relogin=True)
            run = swanlab.init(project=opts["swanlab_project"], experiment_name=output.name,
                               config=settings, logdir=str(output/"swanlog"), mode=mode,
                               **(dict(id=run_id, resume="must") if resume and run_id else {}))
            logger, run_id = swanlab, run.id
        except Exception as exc:
            failure[0] = f"{type(exc).__name__}: {exc}"
    if world > 1:
        dist.broadcast_object_list(failure, src=0)
    if failure[0] is not None:
        raise RuntimeError(f"SwanLab startup failed: {failure[0]}")
    return logger, run_id


def train(settings, resume=None):
    if settings["stage"] == "body":
        from .body_stage import train_body
        return train_body(settings, resume)
    if settings["stage"] == "root":
        from .root_stage import train_root
        return train_root(settings, resume)
    rank, world, local = _distributed()
    opts = settings["train"]
    stage = settings["stage"]
    device = torch.device(f"cuda:{local}" if world > 1 else opts["device"])
    if device.type == "cuda" and device.index is None:
        device = torch.device("cuda", 0)
    torch.set_num_threads(opts.get("cpu_threads", 4))
    torch.manual_seed(opts["seed"])
    if device.type == "cuda":
        torch.cuda.set_device(device)
    config = ModelConfig.from_dict(settings.get("model", {}))
    weights = LossConfig(**settings.get("loss", {}))
    output = Path(settings["output"])
    output.mkdir(parents=True, exist_ok=True)
    corpus = Corpus(settings["cache"], device, rank=rank, world=world, progress=rank == 0,
                    purpose=stage)
    if stage == "tokenizer":
        for length in opts["tokenizer_lengths"]:
            corpus.validate_length(length)
    else:
        if max(opts["history_lengths"])+max(opts["generation_lengths"]) > opts["max_frames"]:
            raise ValueError("Configured history plus generation exceeds max_frames")
        corpus.validate_length(opts["max_frames"])
    manifest_hash = sha256(Path(settings["cache"])/"manifest.json")
    skeleton = Skeleton(settings["urdf"]).to(device)
    if sha256(skeleton.urdf) != corpus.manifest["urdf_sha256"]:
        raise ValueError("Training URDF differs from prepared FK")
    stats = MotionStatistics(config).to(device)
    saved = torch.load(resume, map_location="cpu", weights_only=False) if resume else None
    if saved:
        ModelConfig.from_checkpoint(saved["model_config"])
    if saved and saved["manifest_sha256"] != manifest_hash:
        raise ValueError("Resume data manifest differs from the checkpoint")
    if stage == "tokenizer":
        model = Tokenizer(config).to(device)
        if saved is None:
            fit_statistics(corpus, config, stats, opts["statistics_windows"],
                           opts["microbatch"], seed=opts["seed"])
    elif stage == "generator":
        if saved:
            tokenizer = Tokenizer(config).to(device)
        else:
            tokenizer, stats, tokenizer_config = load_tokenizer(
                settings["tokenizer_checkpoint"], device, corpus.manifest["urdf_sha256"])
            config.validate_tokenizer(tokenizer_config)
        model = Generator(config, tokenizer, stats).to(device)
    else:
        raise ValueError("stage must be tokenizer or generator")
    surface = RobotSurface(skeleton).to(device) if stage == "generator" and weights.penetration else None
    # Keep the official optimizer. Missing dependency is not silently replaced.
    from adam_atan2_pytorch import AdamAtan2
    optimizer = AdamAtan2((p for p in model.parameters() if p.requires_grad), lr=opts["learning_rate"])
    start = 0
    if saved:
        if saved["stage"] != stage or saved["model_config"] != asdict(config):
            raise ValueError("Resume checkpoint stage/model configuration mismatch")
        model.load_state_dict(saved["model"])
        stats.load_state_dict(saved["statistics"])
        optimizer.load_state_dict(saved["optimizer"])
        start = saved["step"]
    if world > 1:
        # Statistics/topology are immutable during updates. Forward-time buffer
        # broadcasts would deadlock ranks with unequal microbatch counts.
        model = DDP(model, device_ids=[local], broadcast_buffers=False)
    raw = model.module if world > 1 else model
    raw.train()
    if stage == "tokenizer":
        raw.latent_stats_ready.fill_(False)
    global_batch = opts["batch_size"]
    if global_batch < world:
        raise ValueError("Global batch must be >= world size")
    if rank == 0:
        (output/"config.yaml").write_text(yaml.safe_dump(settings, sort_keys=False))
        (output/"allocation.json").write_text(json.dumps(dict(frames_per_rank=corpus.allocation,
                                                              global_batch=global_batch, world_size=world)))
    swanlab_run_id = opts.get("swanlab_run_id") or (saved or {}).get("swanlab_run_id")
    logger, swanlab_run_id = _start_logger(opts, settings, output, resume, swanlab_run_id, rank, world)
    trace = (output/"metrics.jsonl").open("a") if rank == 0 else None
    rng = random.Random(opts["seed"] + start)
    torch.manual_seed(opts["seed"]+rank+start)
    if saved and "rng" in saved:
        if len(saved["rng"]) != world:
            raise ValueError("Exact stochastic resume requires the original world size")
        rng_state = saved["rng"][rank]
        rng.setstate(rng_state["length"])
        torch.random.set_rng_state(rng_state["cpu"])
        if device.type == "cuda":
            torch.cuda.set_rng_state(rng_state["cuda"], device)
    autocast = opts.get("precision", "fp32") == "bf16" and device.type == "cuda"
    timer = time.perf_counter()
    last_log_time, last_log_step = timer, start
    pending_logs = []
    bar = trange(start+1, opts["steps"]+1, desc=f"Train {stage}", disable=rank != 0, mininterval=2.)

    def flush_logs():
        nonlocal last_log_time, last_log_step
        if not pending_logs:
            return
        packed = torch.stack([row[1] for row in pending_logs])
        if rank == 0:
            values = packed.cpu().tolist()
            now = time.perf_counter()
            last_step = pending_logs[-1][0]
            recent_rate = (last_step-last_log_step)/(now-last_log_time)
            last_log_time, last_log_step = now, last_step
            loss_count = len(term_names)+1
            for row, data in zip(pending_logs, values):
                row_step, _, row_fsq, row_length, row_allocation, row_lr = row
                if not all(math.isfinite(v) for v in data):
                    raise FloatingPointError(f"Nonfinite loss/gradient at step {row_step}")
                log = {f"train/loss/{k}": v
                       for k, v in zip(("total", *term_names), data[:loss_count])}
                if stage == "tokenizer":
                    log.update({f"train/loss_weighted/{key}":
                                log[f"train/loss/{key}"]*(1. if key == "reconstruction" else getattr(weights, key))
                                for key in term_names})
                else:
                    term_values = dict(zip(term_names, data[1:loss_count]))
                    weighted = _generator_weighted_losses(term_values, weights, row_step, config.latent_dim)
                    log.update({f"train/loss_weighted/{key}": value
                                for key, value in weighted.items()})
                if len(data) > loss_count+1:
                    diagnostic_names = GENERATOR_NAMES if stage == "generator" else MOTION_NAMES
                    log.update(zip(diagnostic_names, data[loss_count+1:]))
                    tp = log["train/contact/true_positive_fraction"]
                    log["train/contact/precision"] = tp/max(log["train/contact/predicted_fraction"], 1e-12)
                    log["train/contact/recall"] = tp/max(log["train/contact/reference_fraction"], 1e-12)
                if row_fsq:
                    log.update(zip(row_fsq, torch.stack(tuple(row_fsq.values())).cpu().tolist()))
                log.update({"train/optimization/gradient_norm": data[loss_count],
                            "train/optimization/learning_rate": row_lr,
                            "performance/updates_per_second": (row_step-start)/(now-timer),
                            "performance/recent_updates_per_second": recent_rate,
                            "performance/samples_per_second": recent_rate*global_batch,
                            "train/sampling/window_frames": row_length,
                            "train/sampling/rank0_batch": row_allocation[0],
                            "train/sampling/min_rank_batch": min(row_allocation),
                            "train/sampling/max_rank_batch": max(row_allocation)})
                if device.type == "cuda":
                    log["performance/rank0_peak_allocated_gib"] = torch.cuda.max_memory_allocated(device)/2**30
                trace.write(json.dumps(dict(step=row_step, **log))+"\n")
                if logger:
                    logger.log(log, step=row_step)
            trace.flush()
        pending_logs.clear()

    def checkpoint(step, final=False):
        state = dict(length=rng.getstate(), cpu=torch.random.get_rng_state(),
                     cuda=torch.cuda.get_rng_state(device) if device.type == "cuda" else None)
        rank_states = [None]*world
        if world > 1:
            dist.all_gather_object(rank_states, state)
        else:
            rank_states[0] = state
        if stage == "tokenizer" and final:
            raw.eval()
            fit_statistics(corpus, config, stats, opts["statistics_windows"], opts["microbatch"],
                           tokenizer=raw, seed=opts["seed"])
        if rank == 0:
            _atomic_torch_save(dict(stage=stage, step=step, model=raw.state_dict(),
                                    model_config=asdict(config), statistics=stats.state_dict(),
                                    optimizer=optimizer.state_dict(), settings=settings,
                                    urdf_sha256=corpus.manifest["urdf_sha256"], joint_names=JOINT_NAMES,
                                    manifest_sha256=manifest_hash, rng=rank_states,
                                    swanlab_run_id=swanlab_run_id),
                               output/f"step-{step:07d}.pt")
        if world > 1:
            # The next stage may immediately read the just-written Tokenizer.
            dist.barrier(device_ids=[local])

    try:
        for step in bar:
            if stage == "tokenizer":
                length = rng.choice(opts["tokenizer_lengths"])
                h, g, f = 4, length-4, 0
            else:
                h = rng.choice(opts["history_lengths"])
                g = rng.choice(opts["generation_lengths"])
                f = rng.choice(range(0, opts["max_frames"]-h-g+1, 4))
                length = h+g+f
            warm = min(1., step/max(1, opts["warmup_steps"]))
            progress = max(0., (step-opts["warmup_steps"])/max(1, opts["steps"]-opts["warmup_steps"]))
            learning_rate = opts["learning_rate"]*warm*.5*(1+math.cos(math.pi*progress))
            for group in optimizer.param_groups:
                group["lr"] = learning_rate
            optimizer.zero_grad(set_to_none=True)
            allocation = corpus.allocate(global_batch, length, seed=opts["seed"], step=step)
            local_batch = allocation[rank]
            if stage == "tokenizer":
                term_names = _TOKENIZER_TERM_NAMES
                diagnostic_names = MOTION_NAMES
            else:
                term_names = _GENERATOR_TERM_NAMES
                diagnostic_names = GENERATOR_NAMES
            if config.local:
                term_names = (*term_names, "joint_velocity")
                if stage == "tokenizer":
                    term_names = (*term_names, "anchor_position", "anchor_rotation")
                if stage == "generator":
                    term_names = (*term_names, "reconstruction")
            log_step = rank == 0 and local_batch > 0 and (
                step % opts["log_every"] == 0 or step == start+1)
            diagnostic_step = log_step and opts.get("motion_metrics", True)
            fsq_step = (rank == 0 and local_batch > 0 and stage == "tokenizer"
                        and step % opts.get("fsq_log_every", 100) == 0)
            if fsq_step:
                histogram = torch.zeros(config.latent_dim, config.levels, device=device)
            if log_step:
                metrics = dict(total=torch.zeros((), device=device),
                               **{name: torch.zeros((), device=device) for name in term_names})
                diagnostic_sum = torch.zeros(len(diagnostic_names) if diagnostic_step else 0,
                                             device=device)
            # Unequal local batches use the same number of DDP reductions:
            # all accumulation is no_sync except each rank's final microbatch.
            if local_batch:
                for begin in range(0, local_batch, opts["microbatch"]):
                    size = min(opts["microbatch"], local_batch-begin)
                    last = begin+size == local_batch
                    sync = model.no_sync() if world > 1 and not last else nullcontext()
                    sample = corpus.sample(size, length, h)
                    if config.local:
                        sample = canonicalize(sample)
                    with sync:
                        if stage == "tokenizer":
                            diagnostics = [] if diagnostic_step else None
                            root, body = features(sample, config)
                            valid = torch.ones(body.shape[:2], device=device, dtype=torch.bool)
                            condition = stats.condition.normalize(root_conditions(root, config.fps, local=config.local))
                            with torch.autocast(device_type=device.type, dtype=torch.bfloat16,
                                                enabled=autocast):
                                decoded, pre, z = model(encoder_body(body, sample["q"], stats), condition, valid)
                            loss, terms = tokenizer_loss(decoded, condition, body, root,
                                                         sample["support_id"], valid, stats,
                                                         skeleton, weights, config.fps, target_q=sample["q"],
                                                         diagnostics=diagnostics)
                            if diagnostic_step:
                                diagnostic_sum += diagnostics[0]*size/local_batch
                            if fsq_step:
                                histogram += fsq_histogram(
                                    z, valid.reshape(size, -1, config.patch).all(-1), config.levels)
                        else:
                            request, batch = training_request(sample, h, g, raw.tokenizer,
                                                              stats, config)
                            with torch.autocast(device_type=device.type, dtype=torch.bfloat16,
                                                enabled=autocast):
                                pred_root, pred_latent, decoded = model(request, batch["latent"])
                            diagnostics = [] if diagnostic_step else None
                            loss, terms = generator_loss(pred_root, pred_latent, decoded, batch,
                                                         request, stats, skeleton, corpus.scene,
                                                         surface, weights, config.fps, step,
                                                         diagnostics=diagnostics)
                            if diagnostic_step:
                                diagnostic_sum += diagnostics[0]*size/local_batch
                        (loss*size*world/global_batch).backward()
                    if log_step:
                        metrics["total"] += loss.detach().float()*size/local_batch
                        for key, value in terms.items():
                            metrics[key] += value.detach().float()*size/local_batch
            else:
                # DDP requires a parameter-connected gradient on every rank. This
                # pass uses finite placeholders but contributes exactly zero data.
                sample = corpus.placeholder(1, length, h)
                if stage == "tokenizer":
                    root, body = features(sample, config)
                    valid = torch.ones(body.shape[:2], device=device, dtype=torch.bool)
                    condition = stats.condition.normalize(root_conditions(root, config.fps, local=config.local))
                    with torch.autocast(device_type=device.type, dtype=torch.bfloat16,
                                        enabled=autocast):
                        decoded, pre, z = model(encoder_body(body, sample["q"], stats), condition, valid)
                    loss = (decoded.sum()+pre.sum()+z.sum())*0
                else:
                    request, batch = training_request(sample, h, g, raw.tokenizer, stats, config)
                    with torch.autocast(device_type=device.type, dtype=torch.bfloat16,
                                        enabled=autocast):
                        pred_root, pred_latent, decoded = model(request, batch["latent"])
                    loss = (pred_root.sum()+pred_latent.sum()+decoded.sum())*0
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"Nonfinite zero-rank placeholder at step {step}")
                loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(raw.parameters(), opts["gradient_clip"])
            optimizer.step()
            fsq_log = {}
            if fsq_step:
                fsq_log = fsq_summary(histogram)
            if log_step:
                packed = torch.cat((torch.stack([*(metrics[name] for name in ("total", *term_names)),
                                      norm.detach().float()]), diagnostic_sum))
                pending_logs.append((step, packed, fsq_log, length, allocation, learning_rate))
            if (len(pending_logs) >= opts.get("log_flush_every", 1) or step == start+1
                    or step % 100 == 0 or step % opts["checkpoint_every"] == 0 or step == opts["steps"]):
                flush_logs()
            if fsq_log and not log_step:
                flush_logs()
                if rank == 0:
                    log = dict(zip(fsq_log, torch.stack(tuple(fsq_log.values())).cpu().tolist()))
                    trace.write(json.dumps(dict(step=step, **log))+"\n")
                    trace.flush()
                    if logger:
                        logger.log(log, step=step)
            if step % opts["checkpoint_every"] == 0 and step < opts["steps"]:
                checkpoint(step)
        checkpoint(opts["steps"], final=True)
    finally:
        if trace:
            trace.close()
        if logger:
            logger.finish()
    return output/f"step-{opts['steps']:07d}.pt"
