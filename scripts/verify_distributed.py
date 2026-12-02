"""Two-rank real-data check, including unequal accumulation and exact resume.

Launch with torch.distributed.run --standalone --nproc_per_node=2.
Uses an existing independent cache with at least two training clips.
"""

import argparse
import json
import os
from pathlib import Path
import random

import torch
import torch.distributed as dist
import yaml

from md_pmg.data import Corpus
from md_pmg.training import train


def _allocations(corpus, settings, steps, rng, first_step):
    result = []
    opts = settings["train"]
    for step in range(first_step, first_step+steps):
        if settings["stage"] == "tokenizer":
            length = rng.choice(opts["tokenizer_lengths"])
        else:
            h = rng.choice(opts["history_lengths"])
            g = rng.choice(opts["generation_lengths"])
            f = rng.choice(range(0, opts["max_frames"]-h-g+1, 4))
            length = h+g+f
        result.append(dict(step=step, length=length,
                           ranks=corpus.allocate(opts["batch_size"], length,
                                                 seed=opts["seed"], step=step)))
    return result


def _summary(allocations, microbatch):
    world = len(allocations[0]["ranks"])
    totals = [sum(item["ranks"][rank] for item in allocations) for rank in range(world)]
    local = sorted({count for item in allocations for count in item["ranks"]})
    return dict(steps=allocations, rank_totals=totals, local_batch_values=local,
                accumulation_counts=sorted({(count+microbatch-1)//microbatch
                                            for count in local if count}))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", required=True)
    parser.add_argument("--urdf", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    torch.use_deterministic_algorithms(True)
    output = Path(args.output)
    project = Path(__file__).resolve().parents[1]
    world = int(os.environ["WORLD_SIZE"])
    if world != 2:
        raise ValueError("This check requires exactly two ranks")
    corpus = Corpus(args.cache, "cpu", rank=0, world=world, purpose="tokenizer",
                    progress=False)
    schedules = {}
    for stage in ("tokenizer", "generator"):
        settings = yaml.safe_load((project/"configs"/f"{stage}.yaml").read_text())
        settings.update(cache=args.cache, urdf=args.urdf, output=str(output/stage))
        settings["train"].update(steps=12, batch_size=9, microbatch=4, statistics_windows=64,
                                 tokenizer_lengths=[28, 52, 124], history_lengths=[8, 16],
                                 max_frames=124, warmup_steps=3, log_every=3,
                                 checkpoint_every=6, swanlab=False)
        schedules[stage] = _allocations(corpus, settings, 12,
                                        random.Random(settings["train"]["seed"]), 1)
        if stage == "tokenizer":
            settings["train"]["learning_rate"] = .0002
        else:
            settings["tokenizer_checkpoint"] = str(tokenizer_checkpoint)
        trained = train(settings)
        if stage == "tokenizer":
            tokenizer_checkpoint = trained
    settings["output"] = str(output/"generator-resumed")
    resumed = train(settings, resume=output/"generator"/"step-0000006.pt")
    if int(os.environ["RANK"]) != 0:
        return
    base = torch.load(trained, map_location="cpu", weights_only=False)
    recovered = torch.load(resumed, map_location="cpu", weights_only=False)
    difference = max(float((v-recovered["model"][k]).abs().max()) for k, v in base["model"].items()
                     if v.is_floating_point())
    tokenizer = torch.load(tokenizer_checkpoint, map_location="cpu", weights_only=False)["model"]
    frozen = all(torch.equal(v, base["model"]["tokenizer."+k]) for k, v in tokenizer.items())
    rng_equal = all(torch.equal(a["cuda"], b["cuda"]) and torch.equal(a["cpu"], b["cpu"])
                    and a["length"] == b["length"] for a, b in zip(base["rng"], recovered["rng"]))
    generator_rng = random.Random(settings["train"]["seed"])
    _allocations(corpus, settings, 6, generator_rng, 1)
    resumed_allocations = _allocations(corpus, settings, 6, generator_rng, 7)
    allocation_resume_exact = resumed_allocations == schedules["generator"][6:]
    long_window = [corpus.allocate(9, 124, seed=settings["train"]["seed"], step=step)
                   for step in range(1, 13)]
    t60_starts = corpus.rank_legal_starts(60).tolist()
    report = dict(world_size=world, global_batch=9, microbatch=4, steps_per_stage=12,
                  allocations={stage: _summary(items, 4)
                               for stage, items in schedules.items()},
                  allocation_resume_exact=allocation_resume_exact,
                  long_window=dict(length=124, legal_starts=corpus.rank_legal_starts(124).tolist(),
                                   allocations=long_window),
                  t60_legal_starts=t60_starts,
                  frozen_tokenizer_exact=frozen, rng_exact=rng_equal,
                  resume_max_abs_difference=difference,
                  device=torch.cuda.get_device_name())
    (output/"distributed-validation.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    if difference > 1e-6 or not frozen or not rng_equal or not allocation_resume_exact:
        raise AssertionError("Distributed freeze/resume/allocation validation failed")
    if any(sum(counts) != 9 for counts in long_window) or not any(counts[1] == 0
                                                                 for counts in long_window):
        raise AssertionError("Long-window allocation did not exercise a zero rank")


if __name__ == "__main__":
    try:
        main()
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()
