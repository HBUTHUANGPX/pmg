#!/usr/bin/env bash
# Local/developer Root-only launcher. No Body or Decoder stage is started.
set -euo pipefail
pmg_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
repo_root="$(cd "${pmg_root}/../.." && pwd)"
pmg_python="${MD_PMG_PYTHON:-python}"
pmg_nproc="${MD_PMG_NPROC:-8}"
export PYTHONPATH="${pmg_root}/src:${repo_root}/algo/md_mogen/src${PYTHONPATH:+:${PYTHONPATH}}"
exec "$pmg_python" -u "${pmg_root}/scripts/train_root_devpod.py" \
  --nproc "$pmg_nproc" --config "${pmg_root}/configs/root_pbfm_devpod8.yaml" "$@"
