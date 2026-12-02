"""Verify the pinned ARDY checkout and its two source-parity tests."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[3]
REVISION = "693f74d13b3d04a0a22ce127ee79c929dd89756b"
FILES = {
    "ardy/model/diffusion.py":
        "783122d3d2782043e956f106ac420d601fcfb653ae4d60e0937f9b41b9887d70",
    "ardy/model/autoencoder/transformer.py":
        "245a9041f67a26c38d307d55568427773a0e3da477cd0b827b0dae0b42e00407",
}
TESTS = (
    "algo/md-pmg/tests/test_networks.py::test_official_diffusion_parity",
    "algo/md-pmg/tests/test_networks.py::test_official_tokenizer_blocks_parity",
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ardy-reference", type=Path, required=True)
    args = parser.parse_args()
    checkout = args.ardy_reference.resolve()
    revision = subprocess.run(
        ("git", "-C", str(checkout), "rev-parse", "HEAD"),
        check=True, capture_output=True, text=True,
    ).stdout.strip()
    actual = {
        relative: hashlib.sha256((checkout / relative).read_bytes()).hexdigest()
        for relative in FILES
    }
    status = subprocess.run(
        ("git", "-C", str(checkout), "status", "--porcelain=v1",
         "--untracked-files=all", "--", *FILES),
        check=True, capture_output=True, text=True,
    ).stdout
    record = {
        "revision": revision,
        "expected_revision": REVISION,
        "hashes": actual,
        "expected_hashes": FILES,
        "dirty_reference_files": status.splitlines(),
    }
    if revision != REVISION or actual != FILES or status:
        print(json.dumps(record | {"exit_code": 1}, indent=2))
        return 1
    command = [
        sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider",
        "--ardy-reference", str(checkout), "--require-official", *TESTS,
    ]
    completed = subprocess.run(command, cwd=ROOT)
    print(json.dumps(record | {
        "tests": list(TESTS),
        "exit_code": completed.returncode,
    }, indent=2))
    return completed.returncode


if __name__ == "__main__":
    raise SystemExit(main())
