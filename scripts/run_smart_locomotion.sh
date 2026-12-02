#!/usr/bin/env bash
# Local-only model demo; never starts, stops or modifies training.
set -euo pipefail
pmg_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
pmg_repo="$(cd "${pmg_root}/../.." && pwd)"
pmg_runtime="${MD_PMG_RUNTIME_DIR:-/home/jerry_huang/HPX_Loco/local_artifacts/md_pmg/smart-locomotion-20261023/runtime}"
pmg_python="${MD_PMG_PYTHON:-/home/jerry_huang/miniconda3/envs/md_gmt_conda/bin/python}"
export PYTHONPATH="${pmg_runtime}/python:${pmg_root}/src:${pmg_repo}/algo/md_mogen/src:${pmg_repo}/algo/md-gmt-lab-6-0/mimic_baseline/source${PYTHONPATH:+:${PYTHONPATH}}"
export LD_LIBRARY_PATH="${pmg_runtime}/cudnn/nvidia/cudnn/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
export MD_MOGEN_SENSOR_DIR="${pmg_repo}/algo/md-gmt-lab-6-0/mimic_baseline/source/mimic_baseline/mimic_baseline/sensors"
export PYTHONDONTWRITEBYTECODE=1
exec "$pmg_python" -u -m md_pmg.smart_viewer \
  --config "${pmg_root}/configs/smart_locomotion.yaml" "$@"
