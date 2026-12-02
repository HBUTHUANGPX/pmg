"""Real-data GPU smoke, frozen-weight check, inference and resume check.

Uses an ALREADY prepared independent md-pmg cache. No remote writes or jobs.
"""

import argparse
import json
import os
from pathlib import Path
import time

import torch
import yaml

from md_pmg.evaluation import evaluate, load_model
from md_pmg.training import train


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", required=True)
    parser.add_argument("--urdf", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    # Exact resume is tested under deterministic kernels. Normal training does
    # not pay this cost; its CUDA reductions can differ at round-off precision.
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    torch.use_deterministic_algorithms(True)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    project = Path(__file__).resolve().parents[1]
    report = dict(scope="Local implementation validation, not trained motion quality",
                  deterministic=True,
                  device=torch.cuda.get_device_name(), stages={})
    torch.cuda.reset_peak_memory_stats()
    for stage, steps, batch, micro in (("tokenizer", 100, 16, 8), ("generator", 50, 8, 4)):
        settings = yaml.safe_load((project/"configs"/f"{stage}.yaml").read_text())
        settings.update(cache=args.cache, urdf=args.urdf, output=str(output/stage))
        settings["train"].update(steps=steps, batch_size=batch, microbatch=micro, statistics_windows=64,
                                 tokenizer_lengths=[28, 52, 80], history_lengths=[8, 16], max_frames=80,
                                 warmup_steps=5, log_every=10, checkpoint_every=steps//2, swanlab=False)
        if stage == "tokenizer":
            settings["train"]["learning_rate"] = .0002  # explicit smoke-only override
        else:
            settings["tokenizer_checkpoint"] = str(tokenizer_checkpoint)
        started = time.perf_counter()
        path = train(settings)
        elapsed = time.perf_counter()-started
        if stage == "tokenizer":
            tokenizer_checkpoint = path
        metrics = [json.loads(x) for x in (output/stage/"metrics.jsonl").read_text().splitlines()]
        report["stages"][stage] = dict(checkpoint=str(path), steps=steps, seconds_with_startup_and_save=elapsed,
                                       first=metrics[0], last=metrics[-1])
        evaluate(path, args.cache, args.urdf, output/f"eval-{stage}", cases=8)
    # CPU loading avoids co-resident model/optimizer copies in GPU timing.
    tok = torch.load(tokenizer_checkpoint, map_location="cpu", weights_only=False)["model"]
    gen = torch.load(path, map_location="cpu", weights_only=False)["model"]
    unchanged = all(torch.equal(value, gen["tokenizer."+key]) for key, value in tok.items())
    if not unchanged:
        raise AssertionError("Frozen Tokenizer changed during generator training")
    report["frozen_tokenizer_exact"] = unchanged
    report["parameters"] = {
        prefix: sum(v.numel() for k, v in gen.items() if k.startswith(prefix+".")
                    and k.endswith(("weight", "bias", "missing", "prefix_position")))
        for prefix in ("tokenizer", "root", "body")
    }
    evaluate(path, args.cache, args.urdf, output/"eval-generator-4", cases=8, steps=4)
    # Resume the checkpoint saved at step25; same budget/seed must reproduce step50.
    settings["output"] = str(output/"generator-resumed")
    resumed = train(settings, resume=output/"generator"/"step-0000025.pt")
    resumed_state = torch.load(resumed, map_location="cpu", weights_only=False)["model"]
    maximum = max(float((v-resumed_state[k]).abs().max()) for k, v in gen.items() if v.is_floating_point())
    report["resume_max_abs_difference"] = maximum
    if maximum > 1e-6:
        raise AssertionError(f"Stochastic resume changed the training path by {maximum}")
    report["peak_allocated_gpu_bytes"] = torch.cuda.max_memory_allocated()
    (output/"validation.json").write_text(json.dumps(report, indent=2))
    print(json.dumps({k: v for k, v in report.items() if k != "stages"}, indent=2))


if __name__ == "__main__":
    main()
