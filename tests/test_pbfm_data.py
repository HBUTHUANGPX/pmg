from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from md_pmg.pbfm_data import (
    DescriptorError,
    build_index,
    convert_reference_for_prepare,
    export_references,
    load_noise,
    read_reference,
    reference_indices_for_noise,
    verify_index,
)
from md_pmg.skeleton import JOINT_NAMES


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _descriptor(path: Path, workspace: Path) -> dict[str, object]:
    return {
        "path": str(path.relative_to(workspace)),
        "sha256": _sha(path),
        "bytes": path.stat().st_size,
    }


def _save_npz(path: Path, **values: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **values)


def _reference(filename: str, workspace: Path, *, frames: int = 3) -> dict[str, object]:
    source_names = list(reversed(JOINT_NAMES))
    canonical = np.arange(len(JOINT_NAMES), dtype=np.float64)[None, :]
    joint_pos = np.repeat(canonical, frames, axis=0) + np.arange(frames)[:, None] * 100
    joint_pos = joint_pos[:, ::-1]
    time = np.arange(frames, dtype=np.float64) / 50.0
    body_names = ["left_heel", "right_toe", "left_toe", "base_link"] + [
        f"body_{index}" for index in range(27)
    ]
    body_pos = np.zeros((frames, 31, 3), dtype=np.float64)
    body_pos[:, 3] = np.arange(frames)[:, None]
    body_quat = np.zeros((frames, 31, 4), dtype=np.float64)
    body_quat[..., 3] = 1.0
    path = workspace / "analysis/references" / filename
    _save_npz(
        path,
        time_sec=time,
        fps=np.asarray(50.0),
        joint_names=np.asarray(source_names),
        joint_pos=joint_pos,
        root_pos_w=np.arange(frames * 3, dtype=np.float64).reshape(frames, 3),
        root_quat_xyzw=np.tile((0.1, 0.2, 0.3, 0.9), (frames, 1)),
        joint_vel=np.zeros((frames, 27), dtype=np.float64),
        root_lin_vel_w=np.zeros((frames, 3), dtype=np.float64),
        root_ang_vel_w=np.zeros((frames, 3), dtype=np.float64),
        body_pos_w=body_pos,
        body_quat_xyzw=body_quat,
        body_names=np.asarray(body_names),
        planned_contacts=np.asarray(
            [[1, 0], [0, 1], [1, 1]], dtype=np.int8
        )[:frames],
    )
    return _descriptor(path, workspace)


def _noise(filename: str, workspace: Path, *, variant: str) -> dict[str, object]:
    time = np.asarray((0.0, 0.02, 0.04), dtype=np.float64)
    source_names = list(reversed(JOINT_NAMES))
    canonical = np.arange(27, dtype=np.float64)[None, :] * 2.0
    joint = np.repeat(canonical, len(time), axis=0)[:, ::-1]
    if variant == "P01":
        values = {
            "time_sec": time,
            "joint_names": np.asarray(source_names),
            "joint_pos": joint,
            "root_pos_w": np.zeros((len(time), 3), dtype=np.float64),
            "root_quat_xyzw": np.tile((0.0, 0.0, 0.0, 1.0), (len(time), 1)),
            "clean_time_at_noisy_s": np.asarray((0.0, 0.01, 0.04)),
            "noisy_to_clean_valid": np.asarray((True, False, True)),
        }
    elif variant in ("R07", "R17"):
        values = {
            "time_sec": time,
            "joint_names": np.asarray(source_names),
            "joint_pos_rad": joint,
            "root_pos_w_m": np.ones((len(time), 3), dtype=np.float64),
            "root_quat_xyzw": np.tile((0.0, 0.0, 0.0, 1.0), (len(time), 1)),
            "time_clean_at_noisy_sec": np.asarray((0.0, 0.025, 0.04)),
            "noisy_pair_valid_mask": np.asarray((True, False, True)),
        }
    elif variant == "R08":
        values = {
            "time_sec": time,
            "target_body_names": np.asarray(("left_ankle_roll_link",)),
            "target_body_pos_w": np.ones((len(time), 1, 3), dtype=np.float64),
            "time_clean_at_noisy_sec": np.asarray((0.0, 0.02, 0.04)),
            "noisy_pair_valid_mask": np.asarray((True, True, True)),
        }
    else:
        raise AssertionError(variant)
    path = workspace / "analysis/noise" / filename
    _save_npz(path, **values)
    return _descriptor(path, workspace)


def _dataset(tmp_path: Path) -> tuple[Path, Path]:
    workspace = tmp_path / "workspace"
    dataset = workspace / "datasets/rx_p2_synthetic"
    dataset.mkdir(parents=True)

    first_reference = _reference("first/reference.npz", workspace)
    second_reference = _reference("second/reference.npz", workspace)
    poison = workspace / "analysis/rollout/POISON_NEVER_READ.npz"
    poison.parent.mkdir(parents=True)
    poison.write_bytes(b"rollout payload must never be opened")
    poison_descriptor = _descriptor(poison, workspace)

    parents = [
        {
            "parent_id": "parent_a",
            "split": "train",
            "split_group_id": "group",
            "style": "Native",
            "source_case_id": "case_a",
            "original_record_canonical_sha256": "a" * 64,
            "source_lineage": {},
            "reference": first_reference,
            "intended_reference": first_reference,
            "selected_actual50": poison_descriptor,
            "actual50": poison_descriptor,
            "actual_contacts": poison_descriptor,
        },
        {
            "parent_id": "parent_b",
            "split": "train",
            "split_group_id": "group",
            "style": "Stiff",
            "source_case_id": "case_b",
            "original_record_canonical_sha256": "b" * 64,
            "source_lineage": {},
            "reference": second_reference,
            "intended_reference": second_reference,
            "selected_actual200": poison_descriptor,
        },
    ]
    pair_specs = (
        ("parent_a", "P01", "joint_root_pose"),
        ("parent_a", "R17", "joint_root_pose"),
        ("parent_b", "R07", "joint_root_pose_with_targets"),
        ("parent_b", "R08", "body_targets_only"),
    )
    pairs = []
    for index, (parent_id, variant, mode) in enumerate(pair_specs):
        trajectory = _noise(f"{parent_id}/{variant}.npz", workspace, variant=variant)
        metadata = workspace / "analysis/metadata" / f"{parent_id}_{variant}.json"
        metadata.parent.mkdir(parents=True, exist_ok=True)
        metadata.write_text(json.dumps({"variant": variant}), encoding="utf-8")
        pairs.append({
            "parent_id": parent_id,
            "variant_id": variant,
            "accepted": True,
            "split": "train",
            "split_group_id": "group",
            "representation_mode": mode,
            "origin": "explicit_rule_augmentation",
            "source_fingerprint_sha256": f"{index + 1:064x}",
            "data_fingerprint_sha256": f"{index + 11:064x}",
            "trajectory": trajectory,
            "metadata": _descriptor(metadata, workspace),
        })

    parents_path = dataset / "parents.jsonl"
    pairs_path = dataset / "pairs.jsonl"
    parents_path.write_text(
        "".join(json.dumps(row) + "\n" for row in parents), encoding="utf-8"
    )
    pairs_path.write_text(
        "".join(json.dumps(row) + "\n" for row in pairs), encoding="utf-8"
    )
    info = {
        "schema": "synthetic.pbfm.v1",
        "complete": True,
        "workspace_relative_root": "../..",
        "parent_count": 2,
        "total_pair_count": 4,
        "validation_parent_count": 0,
        "test_parent_count": 0,
        "split_group_id": "group",
        "sample_hz": 50,
        "quaternion_order": "xyzw",
        "payload_files": {
            "parents.jsonl": _descriptor(parents_path, dataset),
            "pairs.jsonl": _descriptor(pairs_path, dataset),
        },
    }
    (dataset / "dataset_info.json").write_text(json.dumps(info), encoding="utf-8")
    return workspace, dataset


def test_index_is_reference_only_and_metadata_mode_skips_payload_stats(
    tmp_path: Path,
) -> None:
    workspace, dataset = _dataset(tmp_path)
    output = tmp_path / "metadata-index"
    index = build_index(dataset, output, workspace="/path/that/does/not/exist")

    assert index["schema"] == "md_pmg.pbfm_reference_index.v1"
    assert index["counts"] == {
        "references": 2,
        "noise": 4,
        "full_state": 3,
        "full_joint_root_pose": 2,
        "joint_root_pose_with_targets": 1,
        "condition_only": 1,
        "target_only": 1,
        "rollout_selected": 0,
    }
    assert index["integrity"]["metadata_sha256_verified"] is False
    assert index["integrity"]["payload_sha256_verified"] is False
    references = [
        json.loads(line)
        for line in (output / "references.jsonl").read_text().splitlines()
    ]
    assert {row["source_field"] for row in references} == {"reference"}
    assert all("selected_actual50" not in row["source"] for row in references)
    assert all("actual50" not in row["source"] for row in references)
    assert (workspace / "analysis/rollout/POISON_NEVER_READ.npz").exists()


def test_reference_conversion_maps_joints_root_and_quaternion_order(
    tmp_path: Path,
) -> None:
    workspace, dataset = _dataset(tmp_path)
    output = tmp_path / "index"
    build_index(dataset, output)
    reference_row = json.loads((output / "references.jsonl").read_text().splitlines()[0])
    reference = read_reference(reference_row["source"], workspace)
    payload = convert_reference_for_prepare(reference)

    np.testing.assert_array_equal(payload["joint_names"], np.asarray(JOINT_NAMES))
    np.testing.assert_array_equal(payload["joint_pos"], np.repeat(
        np.arange(27, dtype=np.float64)[None, :], 3, axis=0
    ) + np.arange(3)[:, None] * 100)
    np.testing.assert_array_equal(payload["body_names"], np.asarray(["base_link"]))
    np.testing.assert_array_equal(
        payload["body_pos_w"][:, 0], reference["root_pos_w"]
    )
    np.testing.assert_allclose(
        payload["body_quat_w"][:, 0],
        np.tile((0.9, 0.1, 0.2, 0.3), (3, 1)),
    )
    assert payload["body_pos_w"].shape == (3, 1, 3)
    assert payload["body_quat_w"].shape == (3, 1, 4)
    assert float(payload["fps"]) == 50.0
    assert reference["planned_contacts"].shape == (3, 2)

    sampled_25 = convert_reference_for_prepare(reference, export_fps=25)
    assert sampled_25["joint_pos"].shape == (2, 27)


def test_r17_time_warp_mask_and_shuffled_joint_order_are_preserved(
    tmp_path: Path,
) -> None:
    workspace, dataset = _dataset(tmp_path)
    output = tmp_path / "index"
    build_index(dataset, output)
    rows = [json.loads(line) for line in (output / "noise.jsonl").read_text().splitlines()]
    record = next(row for row in rows if row["variant_id"] == "R17")
    noise = load_noise(record, workspace)
    reference_row = next(
        json.loads(line)
        for line in (output / "references.jsonl").read_text().splitlines()
        if json.loads(line)["parent_id"] == "parent_a"
    )
    reference = read_reference(reference_row["source"], workspace)

    np.testing.assert_array_equal(
        noise["noise_to_parent_actual_time"], np.asarray((0.0, 0.025, 0.04))
    )
    np.testing.assert_array_equal(
        noise["noise_valid_mask"], np.asarray((True, False, True))
    )
    np.testing.assert_array_equal(
        noise["joint_pos_rad"], np.repeat(
            np.arange(27, dtype=np.float64)[None, :] * 2, 3, axis=0
        )
    )
    assert noise["time_mapping_preserved"] is True
    assert noise["time_mapping_field"] == "time_clean_at_noisy_sec"
    np.testing.assert_array_equal(
        reference_indices_for_noise(reference, noise),
        np.asarray((0, -1, 2), dtype=np.int64),
    )


def test_target_only_remains_condition_only_without_fabricated_history(
    tmp_path: Path,
) -> None:
    workspace, dataset = _dataset(tmp_path)
    output = tmp_path / "index"
    build_index(dataset, output)
    rows = [json.loads(line) for line in (output / "noise.jsonl").read_text().splitlines()]
    record = next(row for row in rows if row["variant_id"] == "R08")
    noise = load_noise(record, workspace)

    assert record["category"] == "condition_only"
    assert noise["condition_only"] is True
    assert "joint_pos_rad" not in noise
    assert "root_pos_w" not in noise
    np.testing.assert_array_equal(
        noise["target_body_pos_w"], np.ones((3, 1, 3))
    )
    assert noise["condition_only_targets_preserved"] is True


def test_export_and_verification_never_open_poisoned_rollout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    workspace, dataset = _dataset(tmp_path)
    output = tmp_path / "export"
    opened: list[str] = []
    original_load = np.load

    def tracked_load(path, *args, **kwargs):
        opened.append(str(path))
        return original_load(path, *args, **kwargs)

    monkeypatch.setattr(np, "load", tracked_load)
    index = build_index(dataset, output, verify_files=True)
    references = [
        json.loads(line)
        for line in (output / "references.jsonl").read_text().splitlines()
    ]
    manifest = export_references(
        output,
        workspace,
        references,
        workers=1,
        verify_sha256=False,
        index=index,
    )

    assert index["integrity"]["payload_sha256_verified"] is True
    assert manifest["counts"] == {
        "references": 2,
        "train": 2,
        "validation": 0,
        "test": 0,
    }
    assert len(manifest["train"]) == 2
    assert not any("POISON_NEVER_READ" in path for path in opened)
    assert not any("rollout" in path for path in opened)
    assert all(
        Path(row["path"]).is_absolute() and Path(row["path"]).is_file()
        for row in manifest["train"]
    )
    poison = workspace / "analysis/rollout/POISON_NEVER_READ.npz"
    before = len(opened)
    with pytest.raises(DescriptorError, match="actual/rollout"):
        read_reference(_descriptor(poison, workspace), workspace)
    assert len(opened) == before


def test_verify_files_rejects_changed_noise_but_not_via_rollout(
    tmp_path: Path,
) -> None:
    workspace, dataset = _dataset(tmp_path)
    noise_path = workspace / "analysis/noise/parent_a/P01.npz"
    noise_path.write_bytes(noise_path.read_bytes() + b"changed")
    with pytest.raises(DescriptorError, match="changed"):
        build_index(dataset, tmp_path / "bad-index", verify_files=True)


def test_parallel_verifier_checks_only_reference_and_noise_sources(
    tmp_path: Path,
) -> None:
    workspace, dataset = _dataset(tmp_path)
    output = tmp_path / "parallel-verify"
    build_index(dataset, output)
    index = verify_index(output, workers=2)

    assert index["integrity"]["metadata_sha256_verified"] is True
    assert index["integrity"]["payload_sha256_verified"] is True
    assert (workspace / "analysis/rollout/POISON_NEVER_READ.npz").is_file()
