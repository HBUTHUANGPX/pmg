#!/usr/bin/env python3
"""Evaluate independent Root checkpoints without loading a Body network."""
import argparse
import json

from md_pmg.root_evaluation import evaluate_root


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint", "cache", "urdf", "output"):
        parser.add_argument(f"--{name}", required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--cases", type=int, default=77)
    parser.add_argument("--history", type=int, default=8)
    parser.add_argument("--generation", type=int, default=52)
    args = parser.parse_args()
    result = evaluate_root(**vars(args))
    print(json.dumps(dict(step=result["step"], cases=result["cases"], aggregate=result["aggregate"]), indent=2))
