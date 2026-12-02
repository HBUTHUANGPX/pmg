#!/usr/bin/env python3
"""Matched z-up/64-token Tokenizer ablation on cached GPU motion truth.

This is a short, nonconverged ablation runner. All arms use the same architecture,
statistics, initialization, and sampled batch at each step. It intentionally reads
only Tokenizer motion data: no ERP, scene query, renderer, distributed launch, or
remote experiment logger is used.
"""

import argparse
import copy
from dataclasses import asdict, fields
import gc
import json
from pathlib import Path
import random
import time

import torch
from adam_atan2_pytorch import AdamAtan2

from md_pmg.config import LossConfig, ModelConfig
from md_pmg.data import Corpus, features, sha256
from md_pmg.evaluation import load_model
from md_pmg.features import CONTACT, MotionStatistics, ROTATION, root_conditions, rotation_6d_to_matrix
from md_pmg.joint_motion import decode_joints
from md_pmg.local_motion import canonicalize, encoder_body
from md_pmg.losses import tokenizer_loss
from md_pmg.skeleton import JOINT_NAMES, Skeleton
from md_pmg.tokenizer import Tokenizer
from md_pmg.training import _atomic_torch_save, fit_statistics


BASE_MODEL = {
    "decoder_representation": "joint_local_v2",
    "coordinate_frame": "z_up",
    "latent_dim": 64,
    "levels": 64,
}
ARM_SPECS = {
    "A_default": {"model": {}, "loss": {}},
    "B_anchor": {
        "model": {},
        "loss": {"anchor_position": 0.1, "anchor_rotation": 0.1},
    },
    "C_root_rotation": {"model": {}, "loss": {"root_rotation": 4.0}},
    "D_contact_logit": {
        "model": {"contact_head": "logit_bce"},
        "loss": {},
    },
    "E_anchor_contact": {
        "model": {"contact_head": "logit_bce"},
        "loss": {"anchor_position": 0.1, "anchor_rotation": 0.1},
    },
    "F_anchor_root_rotation": {
        "model": {},
        "loss": {"anchor_position": 0.1, "anchor_rotation": 0.1, "root_rotation": 4.0},
    },
}


def _lengths(value):
    result = tuple(int(item) for item in value.split(",") if item.strip())
    if not result:
        raise argparse.ArgumentTypeError("at least one frame length is required")
    return result


def _validate_arguments(args):
    if args.steps < 1 or args.batch < 1:
        raise ValueError("steps and batch must be positive")
    if args.statistics_windows < 1:
        raise ValueError("statistics-windows must be positive")
    if args.validation_batch < 1:
        raise ValueError("validation-batch must be positive")
    if args.log_every < 1:
        raise ValueError("log-every must be positive")
    if args.learning_rate <= 0 or args.gradient_clip <= 0:
        raise ValueError("learning-rate and gradient-clip must be positive")
    if args.warmup < 0:
        raise ValueError("warmup must be nonnegative")
    for length in (*args.lengths, *args.validation_lengths):
        if length < 4 or length > 248 or length % 4:
            raise ValueError(f"length must be a 4-frame block in [4, 248], got {length}")


def _model_config(arm_name):
    overrides = dict(BASE_MODEL)
    overrides.update(ARM_SPECS[arm_name]["model"])
    return ModelConfig.from_dict(overrides)


def _loss_config(overrides):
    known = {field.name for field in fields(LossConfig)}
    unknown = set(overrides) - known
    if unknown:
        raise RuntimeError(f"Unknown LossConfig arm fields: {sorted(unknown)}")
    return LossConfig(**overrides)


def _explicit_arm_specs(names):
    return {
        name: {
            "model": asdict(_model_config(name)),
            "loss": asdict(_loss_config(ARM_SPECS[name]["loss"])),
        }
        for name in names
    }


def _tensor_bytes(tensor):
    return tensor.numel() * tensor.element_size()


def _optimizer_state_bytes(optimizer):
    seen = set()
    total = 0
    for state in optimizer.state.values():
        for value in state.values():
            if torch.is_tensor(value) and value.data_ptr() not in seen:
                seen.add(value.data_ptr())
                total += _tensor_bytes(value)
    return total


def _timing_summary(events):
    if not events:
        return {"samples": 0, "median_ms": None, "mean_ms": None, "p95_ms": None}
    values = torch.tensor(
        [begin.elapsed_time(end) for begin, end in events], dtype=torch.float64
    )
    return {
        "samples": int(values.numel()),
        "median_ms": float(values.median()),
        "mean_ms": float(values.mean()),
        "p95_ms": float(values.quantile(0.95)),
    }


def _write_json(path, payload):
    path.write_text(json.dumps(payload, indent=2, sort_keys=True))


def _validation_sums(motion, target_q, target_body):
    predicted_rotation = motion.rotation.float()
    target_rotation = rotation_6d_to_matrix(
        target_body[..., ROTATION].reshape(*target_body.shape[:2], 32, 6)
    ).float()

    def angle_error(left, right):
        relative = left.transpose(-1, -2) @ right
        cosine = ((relative.diagonal(dim1=-2, dim2=-1).sum(-1) - 1) / 2).clamp(-1, 1)
        return cosine.acos()

    frames = motion.joint_pos.shape[0] * motion.joint_pos.shape[1]
    predicted_contact = motion.body[..., CONTACT] > 0.5
    target_contact = target_body[..., CONTACT] > 0.5
    true_positive = predicted_contact & target_contact
    return {
        "frames": motion.joint_pos.new_tensor(frames),
        "joint_abs_sum": (motion.joint_pos - target_q).abs().sum(),
        "joint_square_sum": (motion.joint_pos - target_q).square().sum(),
        "root_rotation_sum": angle_error(
            predicted_rotation[..., 0, :, :], target_rotation[..., 0, :, :]
        ).sum(),
        "link_rotation_sum": angle_error(
            predicted_rotation[..., 1:28, :, :], target_rotation[..., 1:28, :, :]
        ).sum(),
        "contact_true_positive": true_positive.sum(),
        "contact_predicted_positive": predicted_contact.sum(),
        "contact_target_positive": target_contact.sum(),
        "contact_values": predicted_contact.sum().new_tensor(predicted_contact.numel()),
    }


def _add_sums(total, value):
    if total is None:
        return {key: item.clone() for key, item in value.items()}
    for key in total:
        total[key] += value[key]
    return total


def _summarize_sums(value):
    frames = float(value["frames"])
    contact_values = float(value["contact_values"])
    tp = float(value["contact_true_positive"])
    predicted = float(value["contact_predicted_positive"])
    target = float(value["contact_target_positive"])
    return {
        "frames": int(frames),
        "joint_mae_rad": float(value["joint_abs_sum"]) / max(frames * 27, 1.0),
        "joint_rmse_rad": (float(value["joint_square_sum"]) / max(frames * 27, 1.0)) ** 0.5,
        "root_rotation_mae_rad": float(value["root_rotation_sum"]) / max(frames, 1.0),
        "link_rotation_mae_rad": float(value["link_rotation_sum"]) / max(frames * 27, 1.0),
        "contact_accuracy": (tp + (contact_values - predicted - target + tp)) / max(contact_values, 1.0),
        "contact_precision": tp / max(predicted, 1.0),
        "contact_recall": tp / max(target, 1.0),
        "contact_f1": 2.0 * tp / max(predicted + target, 1.0),
        "contact_predicted_fraction": predicted / max(contact_values, 1.0),
        "contact_target_fraction": target / max(contact_values, 1.0),
        "contact_true_positive_fraction": tp / max(contact_values, 1.0),
    }


@torch.no_grad()
def _validation(model, stats, skeleton, prepared):
    per_length = {}
    overall = None
    for length, item in prepared.items():
        decoded, _, _ = model(item["input"], item["condition"], item["valid"])
        motion = decode_joints(decoded, item["root"], stats, skeleton)
        sums = _validation_sums(motion, item["q"], item["body"])
        per_length[str(length)] = _summarize_sums(sums)
        overall = _add_sums(overall, sums)
    return {
        "lengths": list(prepared),
        "contact_threshold": 0.5,
        "overall": _summarize_sums(overall),
        "per_length": per_length,
    }


def main():
    parser = argparse.ArgumentParser(
        description="Matched z-up/64-token Tokenizer ablation; cached motion only"
    )
    parser.add_argument("--cache", required=True, help="prepared Tokenizer v3 cache")
    parser.add_argument("--urdf", required=True)
    parser.add_argument("--output", required=True, help="new/user-selected result directory")
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--lengths", type=_lengths, default=(28, 52, 80, 124))
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--warmup", type=int, default=50)
    parser.add_argument("--gradient-clip", type=float, default=1.0)
    parser.add_argument("--statistics-windows", type=int, default=512)
    parser.add_argument("--validation-batch", type=int, default=32)
    parser.add_argument("--validation-lengths", type=_lengths, default=None)
    parser.add_argument("--log-every", type=int, default=100)
    parser.add_argument("--seed", type=int, default=20261021)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--cpu-threads", type=int, default=2)
    parser.add_argument("--arms", nargs="+", choices=tuple(ARM_SPECS),
                        default=list(ARM_SPECS)[:5])
    args = parser.parse_args()
    if "A_default" not in args.arms or len(set(args.arms)) != len(args.arms):
        parser.error("Select distinct arms including A_default for the paired baseline")
    names = tuple(args.arms)
    if args.validation_lengths is None:
        args.validation_lengths = args.lengths
    _validate_arguments(args)

    device = torch.device(args.device)
    if device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("compare_zup64.py is a GPU runner and requires CUDA")
    if args.cpu_threads < 1:
        raise ValueError("cpu-threads must be positive")
    if device.index is None:
        device = torch.device('cuda', torch.cuda.current_device())
    torch.cuda.set_device(device)
    torch.set_num_threads(args.cpu_threads)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    manifest_hash = sha256(Path(args.cache) / "manifest.json")
    urdf_hash = sha256(args.urdf)
    source_root = Path(__file__).resolve().parents[1]
    source_hashes = {
        path.name: sha256(path) for path in sorted((source_root / "src/md_pmg").glob("*.py"))
    }
    source_hashes[Path(__file__).name] = sha256(Path(__file__))

    model_configs = {name: _model_config(name) for name in names}
    loss_configs = {
        name: _loss_config(ARM_SPECS[name]["loss"]) for name in names
    }
    explicit_arms = _explicit_arm_specs(names)
    arms = {}
    corpus = Corpus(args.cache, device, purpose="tokenizer")
    skeleton = Skeleton(args.urdf).to(device)
    if corpus.manifest["urdf_sha256"] != urdf_hash:
        raise ValueError("URDF and prepared cache skeleton differ")

    # Fit data statistics once; every arm receives an equal tensor-valued copy.
    shared_stats = MotionStatistics(model_configs["A_default"]).to(device)
    fit_statistics(
        corpus,
        model_configs["A_default"],
        shared_stats,
        args.statistics_windows,
        args.batch,
        seed=args.seed,
    )

    # Construct once, then clone equal parameters into independent arm modules.
    torch.manual_seed(args.seed)
    prototype = Tokenizer(model_configs["A_default"]).to(device)
    for name in names:
        model = copy.deepcopy(prototype).to(device)
        model.config = model_configs[name]
        model.train()
        arm_stats = copy.deepcopy(shared_stats).to(device)
        arm_stats.contact_head = model_configs[name].contact_head
        arms[name] = {
            "model": model,
            "stats": arm_stats,
            "optimizer": AdamAtan2(model.parameters(), lr=args.learning_rate),
            "events": [],
            "nonzero_steps": 0,
        }
    del prototype
    torch.cuda.empty_cache()

    trace_path = output / "trace.jsonl"
    sampler = random.Random(args.seed)
    train_wall_start = time.perf_counter()
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    with trace_path.open("w") as trace:
        for step in range(1, args.steps + 1):
            length = sampler.choice(args.lengths)
            sample = corpus.sample(args.batch, length, 4)
            current = canonicalize(sample)
            root, body = features(current, model_configs["A_default"])
            valid = torch.ones(body.shape[:2], dtype=torch.bool, device=device)
            condition = shared_stats.condition.normalize(
                root_conditions(root, model_configs["A_default"].fps, local=True)
            )
            # Shared GPU inputs; only the loss/head and update differ by arm.
            input_body = encoder_body(body, current["q"], shared_stats)
            log_now = step == 1 or step % args.log_every == 0
            row = {"step": step, "frames": length}
            order = names if step % 2 else tuple(reversed(names))
            for name in order:
                arm = arms[name]
                model = arm["model"]
                stats = arm["stats"]
                optimizer = arm["optimizer"]
                learning_rate = args.learning_rate * min(1.0, step / max(args.warmup, 1))
                for group in optimizer.param_groups:
                    group["lr"] = learning_rate

                begin = torch.cuda.Event(enable_timing=True)
                end = torch.cuda.Event(enable_timing=True)
                begin.record()
                optimizer.zero_grad(set_to_none=True)
                decoded, _, _ = model(input_body, condition, valid)
                loss, terms = tokenizer_loss(
                    decoded,
                    condition,
                    body,
                    root,
                    current["support_id"],
                    valid,
                    stats,
                    skeleton,
                    loss_configs[name],
                    model_configs[name].fps,
                    target_q=current["q"],
                )
                loss.backward()
                gradient_norm = torch.nn.utils.clip_grad_norm_(
                    model.parameters(), args.gradient_clip
                )
                optimizer.step()
                end.record()
                arm["nonzero_steps"] += 1
                if step > args.warmup:
                    arm["events"].append((begin, end))
                if log_now:
                    metrics = torch.stack(
                        (loss.detach(), gradient_norm.detach(), terms["joint"].detach())
                    )
                    if not bool(torch.isfinite(metrics).all()):
                        raise FloatingPointError(f"{name} produced a nonfinite update at step {step}")
                    values = metrics.cpu().tolist()
                    row[name] = {
                        "total": values[0],
                        "gradient_norm": values[1],
                        "joint_loss": values[2],
                        "learning_rate": learning_rate,
                    }
            if log_now:
                trace.write(json.dumps(row, sort_keys=True) + "\n")
                trace.flush()
                print(json.dumps(row, sort_keys=True), flush=True)
    torch.cuda.synchronize(device)
    train_wall_seconds = time.perf_counter() - train_wall_start
    training_peak_allocated = torch.cuda.max_memory_allocated(device)
    training_peak_reserved = torch.cuda.max_memory_reserved(device)

    report = {
        "schema": "md_pmg.compare_zup64.v1",
        "scope": "matched short Tokenizer ablation; not converged generation quality",
        "argv": vars(args),
        "seed": args.seed,
        "shared_model_overrides": dict(BASE_MODEL),
        "arm_specs": explicit_arms,
        "training": {
            "steps": args.steps,
            "batch": args.batch,
            "lengths": list(args.lengths),
            "learning_rate": args.learning_rate,
            "warmup": args.warmup,
            "optimizer": "AdamAtan2",
            "gradient_clip": args.gradient_clip,
            "precision": "fp32",
            "elapsed_seconds": train_wall_seconds,
            "sample": "one shared sampled batch per step, processed by every arm",
            "timing_scope": "per-arm CUDA event interval from zero_grad through optimizer.step; excludes shared data preparation",
            "memory_scope": "process-wide CUDA peak while all selected arms coexist",
            "training_peak_allocated_bytes": training_peak_allocated,
            "training_peak_reserved_bytes": training_peak_reserved,
        },
        "device": {
            "name": torch.cuda.get_device_name(device),
            "capability": list(torch.cuda.get_device_capability(device)),
        },
        "source_sha256": source_hashes,
        "cache_manifest_sha256": manifest_hash,
        "urdf_sha256": urdf_hash,
        "arms": {},
    }

    # Final latent statistics depend on each arm's encoder weights.
    for name, arm in arms.items():
        model = arm["model"]
        stats = arm["stats"]
        post_started = time.perf_counter()
        model.eval()
        fit_statistics(
            corpus,
            model_configs[name],
            stats,
            args.statistics_windows,
            args.batch,
            tokenizer=model,
            seed=args.seed,
        )
        arm["final_statistics_seconds"] = time.perf_counter() - post_started
        checkpoint = output / name / "tokenizer.pt"
        checkpoint.parent.mkdir(parents=True, exist_ok=True)
        _atomic_torch_save(
            {
                "stage": "tokenizer",
                "step": args.steps,
                "model": model.state_dict(),
                "model_config": asdict(model_configs[name]),
                "statistics": stats.state_dict(),
                "optimizer": arm["optimizer"].state_dict(),
                "joint_names": JOINT_NAMES,
                "urdf_sha256": urdf_hash,
                "cache_manifest_sha256": manifest_hash,
                "arm": explicit_arms[name],
                "loss_config": asdict(loss_configs[name]),
                "settings": vars(args),
            },
            checkpoint,
        )
        report["arms"][name] = {
            "checkpoint": str(checkpoint),
            "model_config": asdict(model_configs[name]),
            "loss_config": asdict(loss_configs[name]),
            "parameters": sum(parameter.numel() for parameter in model.parameters()),
            "parameter_bytes": sum(_tensor_bytes(parameter) for parameter in model.parameters()),
            "optimizer_state_bytes": _optimizer_state_bytes(arm["optimizer"]),
            "timed_updates": len(arm["events"]),
            "nonzero_updates": arm["nonzero_steps"],
            "training_step_time": _timing_summary(arm["events"]),
            "final_statistics_seconds": arm["final_statistics_seconds"],
        }
        _write_json(output / "training.json", report)

    # Drop optimizers/models/training data before loading deterministic validation.
    del arms, corpus
    gc.collect()
    torch.cuda.empty_cache()

    validation_corpus = Corpus(args.cache, device, split="validation", purpose="tokenizer")
    if validation_corpus.manifest["urdf_sha256"] != urdf_hash:
        raise ValueError("Validation cache and URDF differ")
    torch.manual_seed(args.seed + 9001)
    prepared = {}
    for length in args.validation_lengths:
        sample = validation_corpus.sample(args.validation_batch, length, 4, augment=False)
        current = canonicalize(sample)
        root, body = features(current, model_configs["A_default"])
        valid = torch.ones(body.shape[:2], dtype=torch.bool, device=device)
        prepared[length] = {
            "input": encoder_body(body, current["q"], shared_stats),
            "condition": shared_stats.condition.normalize(
                root_conditions(root, model_configs["A_default"].fps, local=True)
            ),
            "valid": valid,
            "root": root,
            "body": body,
            "q": current["q"],
        }
    del validation_corpus
    gc.collect()
    torch.cuda.empty_cache()

    for name in names:
        checkpoint = Path(report["arms"][name]["checkpoint"])
        metadata = torch.load(checkpoint, map_location="cpu", weights_only=False)
        if metadata["urdf_sha256"] != urdf_hash or metadata["cache_manifest_sha256"] != manifest_hash:
            raise ValueError(f"{name} checkpoint provenance differs from this experiment")
        del metadata
        model, loaded_stats, loaded_config, _ = load_model(checkpoint, device)
        if asdict(loaded_config) != asdict(model_configs[name]):
            raise ValueError(f"{name} checkpoint model configuration drifted")
        report["arms"][name]["validation"] = _validation(
            model, loaded_stats, skeleton, prepared
        )
        del model, loaded_stats
        gc.collect()
        torch.cuda.empty_cache()

    report["validation"] = {
        "batch": args.validation_batch,
        "lengths": list(args.validation_lengths),
        "split": "validation",
        "sampling": "fixed seed and augment=False; identical shared batches for every arm",
        "metrics": "joint q, root/link rotation in radians, and four-foot contact at threshold 0.5",
    }
    _write_json(output / "summary.json", report)
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
