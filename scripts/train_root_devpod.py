"""Single-node Root training using a local FileStore rendezvous."""

import argparse
import os
from pathlib import Path
import tempfile

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

import train_root_pbfm  # Set source and sensor paths before importing the trainer.
from md_pmg.cli import load_settings
from md_pmg.training import train


def configure_worker_environment(rank, world, store):
    os.environ.update(RANK=str(rank), LOCAL_RANK=str(rank), WORLD_SIZE=str(world))
    os.environ["WARP_CACHE_PATH"] = str(Path(store).parent/f"warp-rank-{rank}")


def worker(rank, world, store, config, overrides, resume):
    configure_worker_environment(rank, world, store)
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", init_method=Path(store).as_uri(), rank=rank,
                            world_size=world, device_id=torch.device("cuda", rank))
    try:
        train(load_settings(config, overrides), resume=resume)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--nproc", type=int, default=8)
    parser.add_argument("--set", action="append", default=[])
    parser.add_argument("--resume")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="md-pmg-root-rendezvous-") as directory:
        mp.spawn(worker, args=(args.nproc, str(Path(directory)/"store"),
                               args.config, args.set, args.resume),
                 nprocs=args.nproc, join=True)
