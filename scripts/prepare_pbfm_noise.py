"""Prepare aligned input-only PBFM noise; never use rollout as supervision."""
import argparse
import json
from pathlib import Path

import torch

from md_pmg.pbfm_history import prepare_noise_cache


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-index", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--workers", type=int, default=32)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()
    torch.set_num_threads(1)
    selected = None
    if args.limit:
        with (Path(args.reference_index) / "references.jsonl").open() as handle:
            selected = [json.loads(next(handle))["id"] for _ in range(args.limit)]
    manifest = prepare_noise_cache(args.reference_index, args.output, workers=args.workers,
                                    selected_ids=selected)
    print(json.dumps(manifest["counts"], indent=2))
