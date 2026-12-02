"""Run listed training stages in order under one distributed process group.

Each ``--set`` override is applied to every ``--config``; ``--resume`` applies
only to the first stage.
"""
import argparse
import gc
import os

import torch
import torch.distributed as dist

from md_pmg.cli import load_settings
from md_pmg.training import train


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", action="append", required=True,
                        help="stage config; list them in execution order")
    parser.add_argument(
        "--set", action="append", default=[],
        help="override applied independently to every listed stage config",
    )
    parser.add_argument("--resume",
                        help="resume checkpoint for the first listed stage only")
    args = parser.parse_args(argv)
    try:
        for index, config in enumerate(args.config):
            settings = load_settings(config, args.set)
            checkpoint = train(settings, resume=args.resume if index == 0 else None)
            if int(os.environ.get("RANK", 0)) == 0:
                print(f"Completed {settings['stage']}: {checkpoint}", flush=True)
            gc.collect()
            torch.cuda.empty_cache()
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
