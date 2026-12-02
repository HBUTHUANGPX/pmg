"""Controlled short runs; preserve the pretrained Tokenizer and production architecture."""

import argparse
import copy
import json
from pathlib import Path
import random
import time

import torch
import yaml

from md_pmg.data import sha256
from md_pmg.evaluation import evaluate
from md_pmg.training import train


ARMS = {"baseline": (0., 0.), "heading": (1., 0.), "heading_seam": (1., .1),
        "seam_only": (0., .1), "heading_low_seam": (.1, .1)}


def prepare(settings, output):
    source = Path(settings["cache"])
    manifest = json.loads((source/"manifest.json").read_text())
    selected = []
    rng = random.Random(20261021)
    counts = {}
    for split, count in (("train", 32), ("validation", 8)):
        for stairs in (False, True):
            rows = [row for row in manifest["records"]
                    if row["split"] == split and row["frames"] >= 100
                    and ("stairs" in row["source"].lower()) == stairs]
            rng.shuffle(rows)
            chosen = copy.deepcopy(rows[:count])
            counts[f"{split}_{'stairs' if stairs else 'flat'}"] = len(chosen)
            for row in chosen:
                row["path"] = str(source/row["path"])
                for variant in row.get("variants", []):
                    variant["path"] = str(source/variant["path"])
            selected.extend(chosen)
    manifest["records"] = selected
    cache = output/"cache"
    cache.mkdir(parents=True, exist_ok=True)
    (cache/"manifest.json").write_text(json.dumps(manifest, indent=2))
    report = dict(counts=counts, source_manifest_sha256=sha256(source/"manifest.json"),
                  tokenizer_sha256=sha256(settings["tokenizer_checkpoint"]))
    (output/"selection.json").write_text(json.dumps(report, indent=2))
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--arm", choices=ARMS)
    parser.add_argument("--steps", type=int, default=500)
    parser.add_argument("--evaluate-only", action="store_true")
    args = parser.parse_args()
    settings = yaml.safe_load(Path(args.config).read_text())
    output = Path(args.output)
    if args.arm is None:
        print(json.dumps(prepare(settings, output), indent=2))
        return
    heading, seam = ARMS[args.arm]
    settings.update(cache=str(output/"cache"), output=str(output/args.arm))
    settings["loss"].update(heading=heading, joint_seam=seam)
    settings["train"].update(
        seed=20261021, batch_size=32, microbatch=32, steps=args.steps,
        warmup_steps=50, history_lengths=[8, 16, 32], max_frames=84,
        checkpoint_every=args.steps, log_every=1, log_flush_every=10,
        swanlab_project="md-pmg-root-body-weight-probe", swanlab=True,
    )
    started = time.perf_counter()
    checkpoint = output/args.arm/f"step-{args.steps:07d}.pt"
    if not args.evaluate_only:
        checkpoint = train(settings)
    saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
    original = torch.load(settings["tokenizer_checkpoint"], map_location="cpu", weights_only=False)
    exact = all(torch.equal(value, saved["model"]["tokenizer."+key])
                for key, value in original["model"].items())
    exact_stats = all(torch.equal(value, saved["statistics"][key])
                      for key, value in original["statistics"].items())
    if not exact or not exact_stats:
        raise AssertionError("Frozen Tokenizer or statistics changed")
    del saved, original
    torch.cuda.empty_cache()
    report = dict(arm=args.arm, steps=args.steps, tokenizer_exact=exact,
                  statistics_exact=exact_stats, seconds=time.perf_counter()-started,
                  scope="Short weight comparison, not a converged quality assessment")
    for count in (4, 10):
        evaluate(checkpoint, settings["cache"], settings["urdf"],
                 output/args.arm/f"evaluation-{count}", cases=16, steps=count, seed=7)
    (output/args.arm/"comparison.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
