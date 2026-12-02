#!/usr/bin/env bash
# Use the two explicit YAML configurations; stop if either stage fails.
set -euo pipefail
pmg_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
pmg_python="${MD_PMG_PYTHON:-python}"
pmg_nproc="${MD_PMG_NPROC:-2}"
export PYTHONPATH="${pmg_root}/src${PYTHONPATH:+:${PYTHONPATH}}"

for stage in tokenizer generator; do
  "$pmg_python" -m torch.distributed.run --standalone --nnodes=1 \
    --nproc_per_node="$pmg_nproc" \
    -m md_pmg.cli train --config "${pmg_root}/configs/devpod_${stage}.yaml"
done
