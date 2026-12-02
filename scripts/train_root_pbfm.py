"""Infra entrypoint with explicit source and standalone sensor locations."""
import os
from pathlib import Path
import sys

project = Path(__file__).resolve().parents[1]
repository = project.parents[1]
sys.path[:0] = [str(project / "src"), str(repository / "algo/md_mogen/src")]
os.environ.setdefault(
    "MD_MOGEN_SENSOR_DIR",
    str(repository / "algo/md-gmt-lab-6-0/mimic_baseline/source/mimic_baseline/mimic_baseline/sensors"),
)

from md_pmg.cli import main

if __name__ == "__main__":
    main()
