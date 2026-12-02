#!/usr/bin/env python3
"""Prepare clean PBFM reference caches, then merge them non-destructively."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

import yaml

from md_pmg.pbfm_cache import finalize_pbfm_cache, prepare_pbfm_cache, verify_final_cache


def _parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", help="YAML defaults; explicit CLI values override it")
    parser.add_argument("--finalize", action="store_true",
                        help="merge completed shards; no payloads are rebuilt")
    parser.add_argument("--reference-index", "--index", dest="reference_index",
                        help="PBFM output directory containing index.json/references.jsonl")
    parser.add_argument("--scene", help="shared PBFM terrain.json")
    parser.add_argument("--output", help="new prepared-cache directory")
    parser.add_argument("--erp-output", help="new ERP sidecar directory")
    parser.add_argument("--urdf", help="RXP2 headless URDF")
    parser.add_argument("--sensor-dir", help="standalone mimic baseline sensors directory")
    parser.add_argument("--old-cache", "--merge-base", dest="old_cache",
                        help="existing 3132-clip cache, read only")
    parser.add_argument("--base-erp-manifest",
                        help="optional explicit base head-29 ERP manifest")
    parser.add_argument("--final-output",
                        help="new combined output directory, separate from both inputs")
    parser.add_argument("--noise-cache", help="optional prepared noise-cache manifest")
    parser.add_argument("--rank", type=int)
    parser.add_argument("--world", type=int)
    parser.add_argument("--limit", type=int,
                        help="global first-N real smoke limit; 0 prepares all selected refs")
    parser.add_argument("--device")
    parser.add_argument("--chunk-frames", type=int)
    parser.add_argument("--verify-views", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--verify-final", action="store_true")
    return parser


def _config(args):
    values = {}
    if args.config:
        values.update(yaml.safe_load(Path(args.config).read_text()) or {})
    for key in (
        "reference_index", "scene", "output", "erp_output", "urdf",
        "sensor_dir", "old_cache", "base_erp_manifest", "final_output",
        "noise_cache", "rank", "world", "limit", "device", "chunk_frames",
        "verify_views",
    ):
        value = getattr(args, key, None)
        if value is not None:
            values[key] = value
    values.setdefault("rank", int(os.environ.get("RANK", 0)))
    values.setdefault("world", int(os.environ.get("WORLD_SIZE", 1)))
    return values


def main(argv=None):
    args = _parser().parse_args(argv)
    values = _config(args)
    if values.get("chunk_frames", 256) not in (128, 256):
        raise SystemExit("--chunk-frames must be 128 or 256")
    if args.finalize:
        required = ("output", "old_cache", "final_output", "urdf")
        missing = [key for key in required if not values.get(key)]
        if missing:
            raise SystemExit(f"Finalize requires: {', '.join(missing)}")
        manifest = finalize_pbfm_cache(values)
        report = (
            verify_final_cache(manifest, verify_views=values.get("verify_views", True))
            if args.verify_final else {"manifest": str(Path(manifest).resolve())}
        )
        report.update(status="ok", finalized=True, payloads_rebuilt=0)
        print(json.dumps(report, sort_keys=True, indent=2))
        return 0

    required = ("reference_index", "scene", "output", "erp_output", "urdf", "old_cache")
    missing = [key for key in required if not values.get(key)]
    if missing:
        raise SystemExit(f"Prepare requires: {', '.join(missing)}")
    shard = prepare_pbfm_cache(values)
    print(json.dumps({
        "status": "ok",
        "rank": values.get("rank", int(os.environ.get("RANK", 0))),
        "world": values.get("world", int(os.environ.get("WORLD_SIZE", 1))),
        "shard": str(Path(shard).resolve()),
        "limit": int(values.get("limit", 0)),
    }, sort_keys=True, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
