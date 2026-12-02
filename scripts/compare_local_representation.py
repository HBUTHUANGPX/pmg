"""Paired short Tokenizer experiment; identical samples and shared-shape initialization."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import random
import time

import torch
from adam_atan2_pytorch import AdamAtan2

from md_pmg.config import ModelConfig, LossConfig
from md_pmg.data import Corpus, features, sha256
from md_pmg.features import MotionStatistics, root_conditions
from md_pmg.local_motion import canonicalize, encoder_body
from md_pmg.tokenizer import Tokenizer
from md_pmg.skeleton import Skeleton, JOINT_NAMES
from md_pmg.losses import tokenizer_loss
from md_pmg.training import fit_statistics, _atomic_torch_save
from md_pmg.evaluation import evaluate


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", required=True)
    parser.add_argument("--urdf", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    torch.set_num_threads(2)
    torch.manual_seed(20261021)
    corpus = Corpus(args.cache, device, purpose="tokenizer")
    skeleton = Skeleton(args.urdf).to(device)
    arms = {}
    for name, representation in (("baseline", "joint_fk_v1"), ("local", "joint_local_v2")):
        config = ModelConfig(decoder_representation=representation)
        stats = MotionStatistics(config).to(device)
        fit_statistics(corpus, config, stats, 512, args.batch, seed=20261021)
        torch.manual_seed(20261021)
        model = Tokenizer(config).to(device)
        arms[name] = dict(config=config, stats=stats, model=model,
                          optimizer=AdamAtan2(model.parameters(), lr=2e-5), times=[])
    # Different projection shapes otherwise consume different random draws.
    baseline = arms["baseline"]["model"].state_dict()
    with torch.no_grad():
        for name, value in arms["local"]["model"].state_dict().items():
            if name in baseline and value.shape == baseline[name].shape:
                value.copy_(baseline[name])
    rng = random.Random(20261021)
    weights = LossConfig()
    trace = output/"trace.jsonl"
    started = time.perf_counter()
    with trace.open("w") as log:
        for step in range(1, args.steps+1):
            length = rng.choice((28, 52, 80, 124))
            sample = corpus.sample(args.batch, length, 4)
            row = dict(step=step, frames=length)
            # Alternate order to reduce bias from other GPU users and thermal drift.
            order = ("baseline", "local") if step % 2 else ("local", "baseline")
            for name in order:
                arm = arms[name]
                model, stats, config = arm["model"], arm["stats"], arm["config"]
                optimizer = arm["optimizer"]
                for group in optimizer.param_groups:
                    group["lr"] = 2e-5*min(1., step/50)
                begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                begin.record()
                current = canonicalize(sample) if config.local else sample
                root, body = features(current, config)
                valid = torch.ones(body.shape[:2], dtype=torch.bool, device=device)
                condition = stats.condition.normalize(root_conditions(root, config.fps, local=config.local))
                optimizer.zero_grad(set_to_none=True)
                decoded, _, _ = model(encoder_body(body, current["q"], stats), condition, valid)
                loss, terms = tokenizer_loss(decoded, condition, body, root, current["support_id"],
                                             valid, stats, skeleton, weights, config.fps,
                                             target_q=current["q"])
                loss.backward()
                norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
                optimizer.step()
                end.record()
                if step > 100:
                    arm["times"].append((begin, end))
                if step % 100 == 0 or step == 1:
                    values = torch.stack((loss.detach(), norm.detach(), terms["joint"].detach())).cpu().tolist()
                    if not all(torch.isfinite(torch.tensor(values))):
                        raise FloatingPointError(f"{name} nonfinite update {step}")
                    row[name] = dict(total=values[0], gradient_norm=values[1], joint_loss=values[2])
            if step % 100 == 0 or step == 1:
                log.write(json.dumps(row)+"\n")
                log.flush()
                print(json.dumps(row), flush=True)
    torch.cuda.synchronize()
    report = dict(steps=args.steps, batch=args.batch, seed=20261021,
                  elapsed_seconds=time.perf_counter()-started,
                  device=torch.cuda.get_device_name(), shared_gpu=True,
                  scope="Matched short representation bundle comparison; not converged generation quality",
                  source_sha256={str(p.name): sha256(p) for p in
                                 (Path(__file__).resolve().parents[1]/"src/md_pmg").glob("*.py")},
                  cache_manifest_sha256=sha256(Path(args.cache)/"manifest.json"), arms={})
    for name, arm in arms.items():
        model, config, stats = arm["model"].eval(), arm["config"], arm["stats"]
        fit_statistics(corpus, config, stats, 512, args.batch, tokenizer=model, seed=20261021)
        timings = torch.tensor([begin.elapsed_time(end) for begin, end in arm["times"]])
        summary = dict(parameters=sum(p.numel() for p in model.parameters()),
                       step_median_ms=timings.median().item() if timings.numel() else None,
                       step_p95_ms=timings.quantile(.95).item() if timings.numel() else None)
        checkpoint = output/name/"tokenizer.pt"
        checkpoint.parent.mkdir(parents=True, exist_ok=True)
        _atomic_torch_save(dict(stage="tokenizer", step=args.steps, model=model.state_dict(),
                               model_config=asdict(config), statistics=stats.state_dict(),
                               joint_names=JOINT_NAMES, urdf_sha256=sha256(args.urdf),
                               settings=vars(args)), checkpoint)
        report["arms"][name] = summary
    (output/"summary.json").write_text(json.dumps(report, indent=2))
    # Release optimizer states before physical/geometry evaluation.
    del arms, corpus
    torch.cuda.empty_cache()
    for name in ("baseline", "local"):
        evaluate(output/name/"tokenizer.pt", args.cache, args.urdf,
                 output/name/"evaluation", cases=16, seed=7, device=args.device)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
