import re
from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[1]


def _yaml(relative):
    return yaml.safe_load((ROOT / relative).read_text())


def test_prepare_uses_full_source_and_separate_output():
    settings = _yaml("configs/prepare_small3812.yaml")
    assert settings["workers"] == 32
    assert settings["cpu_threads"] == 1
    assert settings["device"] == "cpu"
    assert settings["include_variants"] is True
    assert settings["output"] == (
        "/data/nas_ray/motion_datasets/md_pmg/small3812-25hz-v2-20261020"
    )
    assert settings["motion_manifest"].startswith(
        "/data/nas_ray/motion_datasets/md_mogen/"
    )
    assert settings["erp_cache"].startswith(
        "/data/nas_ray/motion_datasets/md_mogen/"
    )
    assert not settings["output"].startswith(
        "/data/nas_ray/motion_datasets/md_mogen/"
    )


def test_stages_share_model_loss_and_checkpoint_contract():
    tokenizer = _yaml("configs/small3812_tokenizer.yaml")
    generator = _yaml("configs/small3812_generator.yaml")

    assert tokenizer["stage"] == "tokenizer"
    assert generator["stage"] == "generator"
    assert tokenizer["model"] == generator["model"]
    assert tokenizer["loss"] == {
        key: value for key, value in generator["loss"].items()
        if key not in ("heading", "joint_seam")
    }
    assert tokenizer["cache"] == generator["cache"]
    assert tokenizer["train"]["steps"] == 100000
    assert generator["train"]["steps"] == 100000
    assert tokenizer["train"]["batch_size"] == 128
    assert generator["train"]["batch_size"] == 512
    assert generator["tokenizer_checkpoint"] == (
        tokenizer["output"] + "/step-0100000.pt"
    )


def test_job_is_one_task_two_separate_cloud_runs_with_pinned_dependencies():
    tokenizer = _yaml("configs/small3812_tokenizer.yaml")
    generator = _yaml("configs/small3812_generator.yaml")
    job = _yaml("jobs/small3812_16gpu.yaml")

    assert job["num_gpus"] == 16
    assert len(job["tasks"]) == 1
    task = job["tasks"][0]
    assert task["type"] == "robot_trainer"
    assert task["entry"] == "scripts/train_sequence.py"
    assert task["args"] == [
        "--config",
        "configs/small3812_tokenizer.yaml",
        "--config",
        "configs/small3812_generator.yaml",
    ]
    commit_sha = job["git_workspace"]["repos"][0]["commit_sha"]
    assert commit_sha == "hpx_codex/base" or (
        isinstance(commit_sha, str) and re.fullmatch(r"[0-9a-fA-F]{40}", commit_sha)
    )
    assert "warp-lang==1.11.1" in job["pip_packages"]
    assert "adam-atan2-pytorch==0.4.1" in job["pip_packages"]
    assert "swanlab==0.9.4" in job["pip_packages"]

    assert tokenizer["output"] != generator["output"]
    assert tokenizer["train"]["swanlab"] is True
    assert generator["train"]["swanlab"] is True
    assert tokenizer["train"]["swanlab_mode"] == "cloud"
    assert generator["train"]["swanlab_mode"] == "cloud"
    assert tokenizer["train"]["swanlab_project"] == generator["train"]["swanlab_project"]
