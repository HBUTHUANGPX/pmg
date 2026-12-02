"""Paired GPU timing of detached diagnostics; no optimizer updates."""

import argparse
import json
import statistics
import time

import torch
import yaml

from md_pmg.config import LossConfig
from md_pmg.data import Corpus, training_request
from md_pmg.evaluation import load_model
from md_pmg.generator import Generator
from md_pmg.geometry import RobotSurface
from md_pmg.losses import generator_loss
from md_pmg.skeleton import Skeleton


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--cache", required=True)
    parser.add_argument("--repeats", type=int, default=20)
    args = parser.parse_args()
    settings = yaml.safe_load(open(args.config))
    torch.set_num_threads(2)
    torch.manual_seed(7)
    tokenizer, stats, config, _ = load_model(settings["tokenizer_checkpoint"], "cuda")
    model = Generator(config, tokenizer, stats).cuda()
    skeleton = Skeleton(settings["urdf"]).cuda()
    surface = RobotSurface(skeleton).cuda()
    corpus = Corpus(args.cache, "cuda", progress=False)
    sample = corpus.sample(32, 60, 8)
    request, batch = training_request(sample, 8, 52, tokenizer, stats, config)
    weights = LossConfig(**settings["loss"])
    noise = torch.randn_like(batch["latent"])
    timestep = torch.full((32,), 5, dtype=torch.long, device="cuda")

    def update(enabled):
        model.zero_grad(set_to_none=True)
        root, latent, decoded = model(request, batch["latent"], time=timestep, noise=noise)
        diagnostics = [] if enabled else None
        loss, _ = generator_loss(root, latent, decoded, batch, request, stats, skeleton,
                                 corpus.scene, surface, weights, config.fps, 1000,
                                 diagnostics=diagnostics)
        loss.backward()
        return loss.detach()

    for i in range(6):
        update(bool(i % 2))
    times = {False: [], True: []}
    losses = {}
    for repeat in range(args.repeats):
        for enabled in ((False, True) if repeat % 2 == 0 else (True, False)):
            torch.cuda.synchronize()
            start = time.perf_counter()
            losses[enabled] = update(enabled)
            torch.cuda.synchronize()
            times[enabled].append(time.perf_counter()-start)
    torch.testing.assert_close(losses[False], losses[True], atol=0, rtol=0)
    off, on = (statistics.median(times[key]) for key in (False, True))
    print(json.dumps(dict(without_metrics_ms=off*1000, with_metrics_ms=on*1000,
                          overhead_percent=(on/off-1)*100,
                          same_loss=True, repeats=args.repeats,
                          note="Paired shared-GPU measurement; not exclusive throughput"), indent=2))


if __name__ == "__main__":
    main()
