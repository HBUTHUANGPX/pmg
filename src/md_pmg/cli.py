"""YAML configuration; --set section.key=value overrides any existing setting."""

import argparse
from pathlib import Path
import yaml


def load_settings(path, overrides=()):
    settings = yaml.safe_load(Path(path).read_text())
    for item in overrides:
        key, value = item.split("=", 1)
        current = settings
        parts = key.split(".")
        for part in parts[:-1]:
            current = current[part]
        if parts[-1] not in current:
            raise KeyError(f"Unknown override: {key}")
        current[parts[-1]] = yaml.safe_load(value)
    return settings


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("prepare", "train", "evaluate"))
    parser.add_argument("--config", required=True)
    parser.add_argument("--set", action="append", default=[])
    parser.add_argument("--resume")
    args = parser.parse_args()
    settings = load_settings(args.config, args.set)
    if args.action == "prepare":
        from .data import prepare
        result = prepare(settings)
        print(f"Prepared {len(result['records'])} clips at {settings['output']}")
    elif args.action == "train":
        import torch.distributed as dist
        from .training import train
        try:
            print(train(settings, args.resume))
        finally:
            if dist.is_initialized():
                dist.destroy_process_group()
    else:
        import json
        from .evaluation import evaluate
        print(json.dumps(evaluate(**settings), indent=2))


if __name__ == "__main__":
    main()
