#!/usr/bin/env python3
"""Build the PBFM reference index and optionally export prepare-compatible references."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from md_pmg.pbfm_data import build_and_export


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Index clean PBFM references and noisy inputs. Rollout states and "
            "measured contacts are out of contract and are never read."
        )
    )
    parser.add_argument(
        "--dataset", required=True,
        help="dataset directory containing dataset_info.json, parents.jsonl, pairs.jsonl",
    )
    parser.add_argument(
        "--workspace", default=None,
        help=(
            "path prefixed to workspace-relative descriptors; defaults to "
            "dataset_info.workspace_relative_root"
        ),
    )
    parser.add_argument(
        "--output", required=True,
        help="new output directory; existing paths are rejected to avoid overwrites",
    )
    parser.add_argument(
        "--export-references", action="store_true",
        help="write robot/<parent>.npz files and a prepare train manifest",
    )
    parser.add_argument(
        "--workers", type=int, default=1,
        help="CPU worker processes for optional hashing/export (suggested: 16)",
    )
    parser.add_argument(
        "--verify-files", action="store_true",
        help="verify dataset metadata plus all reference/noise SHA256 values once",
    )
    parser.add_argument(
        "--fps", type=int, choices=(25, 50), default=50,
        help="export sampling rate; default 50 preserves native 50Hz references",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    if args.workers < 1:
        raise SystemExit("--workers must be at least 1")
    output = Path(args.output)
    if output.exists():
        raise SystemExit(f"refusing to overwrite existing output path: {output}")
    index, manifest = build_and_export(
        args.dataset,
        args.workspace,
        output,
        export_reference_files=args.export_references,
        fps=float(args.fps),
        workers=args.workers,
        verify_files=args.verify_files,
    )
    report = {
        "status": "ok",
        "output": str(output),
        "index_schema": index["schema"],
        "counts": index["counts"],
        "integrity": index["integrity"],
        "exported": manifest is not None,
        "exported_references": manifest["counts"]["references"] if manifest else 0,
        "rollout_selected": 0,
        "erp_sidecars_prepared": False,
        "dataset_merged": False,
    }
    print(json.dumps(report, sort_keys=True, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
