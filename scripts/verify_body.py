"""Local Body-stage acceptance with real checkpoints/cache; never touches Root jobs."""

import argparse
import json
from pathlib import Path
import time

import torch
from torch.utils._python_dispatch import TorchDispatchMode
import yaml

from md_pmg.body_model import prepare_body_request, choose_root_path, mix_generated_history, sample_body_time
from md_pmg.body_losses import BodyLossConfig, body_loss
from md_pmg.body_observation import BodyObservation
from md_pmg.body_stage import load_body_base
from md_pmg.data import Corpus, sha256
from md_pmg.config import ModelConfig
from md_pmg.evaluation import load_model
from md_pmg.geometry import RobotSurface
from md_pmg.joint_motion import decode_joints
from md_pmg.local_motion import canonicalize, encoder_body
from md_pmg.data import features
from md_pmg.skeleton import Skeleton
from md_pmg.training import train


class HostTransferAudit(TorchDispatchMode):
    def __init__(self):
        self.cuda_scalars = []
        self.device_to_host = []

    def __torch_dispatch__(self, function, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        if args and isinstance(args[0], torch.Tensor) and args[0].is_cuda:
            if function == torch.ops.aten._local_scalar_dense.default:
                import traceback
                self.cuda_scalars.append(traceback.format_stack(limit=12))
            if function == torch.ops.aten._to_copy.default and str(kwargs.get("device")) == "cpu":
                self.device_to_host.append(str(function))
        return function(*args, **kwargs)


@torch.no_grad()
def paired(model, sample, skeleton):
    torch.manual_seed(7)
    request, batch = prepare_body_request(sample, 8, 16, model.tokenizer, model.stats,
                                           model.config, spatial_drop=1.)
    noise = torch.randn_like(batch["latent"])
    result = {}
    for name, path in (("true_root", batch["root"]), ("predicted_root", None)):
        root, _, decoded = model.generate(request, steps=4, noise=noise, root_path=path)
        motion = decode_joints(decoded, model.stats.root.denormalize(root), model.stats, skeleton)
        result[name] = dict(joint_mae_deg=float((motion.joint_pos-batch["q"]).abs().mean()*180/torch.pi),
                            joint_speed_rms_rad_s=float(((motion.joint_pos[:, 1:]-motion.joint_pos[:, :-1])*25).square().mean().sqrt()))
    root, body = features(sample, model.config)
    valid = torch.ones(root.shape[:2], device=root.device, dtype=torch.bool)
    from md_pmg.features import root_conditions
    condition = model.stats.condition.normalize(root_conditions(root, 25, local=True))
    decoded, _, _ = model.tokenizer(encoder_body(body, sample["q"], model.stats), condition, valid)
    return result, decoded.cpu()


def main():
    parser = argparse.ArgumentParser()
    for name in ("cache", "urdf", "tokenizer", "root", "output"):
        parser.add_argument(f"--{name}", required=True)
    parser.add_argument("--steps", type=int, default=16)
    parser.add_argument("--benchmark-batch", type=int, default=64)
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.manual_seed(7)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    settings = yaml.safe_load((Path(__file__).resolve().parents[1]/"configs/body_head29_w256.yaml").read_text())
    settings.update(cache=args.cache, urdf=args.urdf, tokenizer_checkpoint=args.tokenizer,
                    root_checkpoint=args.root, output=str(output/"train"))
    settings["train"].update(batch_size=4, microbatch=2, steps=args.steps,
        history_lengths=[8, 16], generation_lengths=[16, 52], history_advances=[4, 8],
        max_frames=96, swanlab=False, checkpoint_every=max(1, args.steps//2), warmup_steps=1)
    settings["loss"]["auxiliary_warmup"] = 1
    config = ModelConfig.from_dict(settings["model"])
    skeleton = Skeleton(args.urdf).to("cuda")
    original, _ = load_body_base(config, args.tokenizer, args.root, "cuda", sha256(args.urdf))
    original.eval()
    corpus = Corpus(args.cache, "cuda", split="validation", progress=False)
    sample = canonicalize(corpus.sample(2, 24, 8, augment=False))
    before, reconstruction = paired(original, sample, skeleton)
    frozen = {k: v.cpu().clone() for k, v in original.state_dict().items()
              if not k.startswith("body.")}
    del original, corpus
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    path = train(settings)
    elapsed = time.perf_counter()-started
    trained, _, _, checkpoint = load_model(path, "cuda")
    after, reconstructed = paired(trained, sample, skeleton)
    current = trained.state_dict()
    assert all(torch.equal(v, current[k].cpu()) for k, v in frozen.items())
    assert torch.equal(reconstruction, reconstructed)
    baseline = {k: v.cpu().clone() for k, v in current.items()}
    # Resume the original budget from its midpoint, not from a re-created model
    # or extended schedule. Compare the full final state with uninterrupted run.
    midpoint = output/"train"/f"step-{max(1, args.steps//2):07d}.pt"
    train(settings, resume=midpoint)
    resumed_checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    resumed = resumed_checkpoint["model"]
    resume_max_error = 0.
    for key, value in baseline.items():
        if not key.startswith("body."):
            assert torch.equal(value, resumed[key])
        else:
            torch.testing.assert_close(resumed[key], value, rtol=1e-5, atol=2e-5)
            resume_max_error = max(resume_max_error, float((resumed[key]-value).abs().max()))
    for first, second in zip(checkpoint["rng"], resumed_checkpoint["rng"]):
        assert first["length"] == second["length"]
        assert torch.equal(first["cpu"], second["cpu"])
        assert torch.equal(first["cuda"], second["cuda"])

    # Time the actual training components after startup; no logger/checkpoint I/O.
    corpus = Corpus(args.cache, "cuda", progress=False, raycast=True)
    observer = BodyObservation(corpus.ray_scenes, skeleton, args.urdf, "cuda")
    surface = RobotSurface(skeleton).to("cuda")
    weights = BodyLossConfig(**settings["loss"])
    events = [torch.cuda.Event(enable_timing=True) for _ in range(7)]

    def step():
        trained.train().zero_grad(set_to_none=True)
        events[0].record()
        batch_sample = canonicalize(corpus.sample(args.benchmark_batch, 80, 16, next_history=24))
        events[1].record()
        batch_sample, _ = mix_generated_history(trained, batch_sample, 16, 52, 8,
            skeleton, observer, probability=.5, steps=4, step=1)
        events[2].record()
        request, batch = prepare_body_request(batch_sample, 16, 52, trained.tokenizer,
                                               trained.stats, config)
        path, _ = choose_root_path(trained, request, batch["root"], .5, step=1)
        events[3].record()
        times, geometry_index = sample_body_time(args.benchmark_batch, 10, 2, "cuda", step=1)
        latent, decoded = trained(request, batch["latent"], path, time=times)
        events[4].record()
        loss, _ = body_loss(latent, decoded, path, batch, request, trained.stats, skeleton,
                            corpus.scene, surface, weights, 25, 1000, time=times,
                            geometry_index=geometry_index)
        events[5].record()
        loss.backward()
        events[6].record()

    step()
    torch.cuda.synchronize()
    measurements = []
    for _ in range(5):
        step()
        torch.cuda.synchronize()
        measurements.append([events[i].elapsed_time(events[i+1]) for i in range(6)])
    phase = ("sample", "generated_history_and_erp", "request_and_root_mix", "body_decoder_forward",
             "objectives", "backward")
    timings = {key: sum(row[i] for row in measurements)/len(measurements) for i, key in enumerate(phase)}
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                            torch.profiler.ProfilerActivity.CUDA]) as prof:
        step()
        torch.cuda.synchronize()
    # CPU metadata scalar reads do not imply a CUDA synchronization. Inspect
    # dispatch inputs as well as profiler events to distinguish the two.
    audit = HostTransferAudit()
    with audit:
        step()
    host_sync = dict(cuda_scalar_reads=audit.cuda_scalars, device_to_host=audit.device_to_host)
    (output/"host-transfer-audit.json").write_text(json.dumps(host_sync, indent=2))
    assert not audit.cuda_scalars and not audit.device_to_host, host_sync
    metrics = [json.loads(line) for line in (output/"train/metrics.jsonl").read_text().splitlines()]
    report = dict(status="passed", checkpoint=str(path), root_step=checkpoint["root_step"],
        steps=args.steps, seconds_including_startup=elapsed,
        all_frozen_parameters_and_buffers_bitwise_unchanged=True,
        tokenizer_conditional_reconstruction_bitwise_unchanged=True,
        single_gpu_resume_rng_bitwise_equal=True,
        single_gpu_resume_body_max_parameter_abs_error=resume_max_error,
        before=before, after=after,
        first_training_loss=metrics[0]["train/loss/total"],
        final_training_loss=metrics[-1]["train/loss/total"],
        phase_ms=timings, profiled_hot_path_host_scalar_or_dtoh=host_sync,
        peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30,
        benchmark_microbatch=args.benchmark_batch,
        note="Local plumbing/gradient/performance acceptance only; short training does not establish generation quality.")
    (output/"report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
