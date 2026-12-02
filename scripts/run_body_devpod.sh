#!/usr/bin/env bash
# Explicit launch only after Root evaluation. Never starts or stops Root.
set -euo pipefail
pmg_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
pmg_python="${MD_PMG_PYTHON:-python}"
pmg_nproc="${MD_PMG_NPROC:-8}"
export PYTHONPATH="${pmg_root}/src${PYTHONPATH:+:${PYTHONPATH}}"
exec "$pmg_python" -u -m torch.distributed.run --standalone --nnodes=1 \
  --nproc_per_node="$pmg_nproc" -m md_pmg.cli train \
  --config "${pmg_root}/configs/body_head29_w256.yaml" "$@"
