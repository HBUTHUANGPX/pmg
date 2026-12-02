"""Strict reference and noise input adapters for the PBFM dataset.

The PBFM index has two independent payload classes:

* clean references, read only from a parent's ``reference`` descriptor; and
* noisy model inputs, read only from an accepted pair's ``trajectory`` descriptor.

Rollout states and measured contacts are deliberately outside this module's
descriptor vocabulary.  In particular, a source lineage may mention a rollout,
but this module never follows that lineage.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
import re
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

from .skeleton import JOINT_NAMES


INDEX_SCHEMA = "md_pmg.pbfm_reference_index.v1"
EXPORT_SCHEMA = "md_pmg.pbfm_reference_export.v1"

FULL_STATE_MODE = "joint_root_pose"
FULL_STATE_WITH_TARGETS_MODE = "joint_root_pose_with_targets"
TARGET_ONLY_MODE = "body_targets_only"
FULL_STATE_MODES = frozenset((FULL_STATE_MODE, FULL_STATE_WITH_TARGETS_MODE))
TARGET_ONLY_MODES = frozenset((TARGET_ONLY_MODE,))

REFERENCE_FIELDS = frozenset((
    "time_sec", "fps", "joint_names", "joint_pos", "root_pos_w",
    "root_quat_xyzw", "joint_vel", "body_pos_w",
    "body_quat_xyzw", "body_names", "planned_contacts",
))
TARGET_ONLY_VARIANTS = frozenset(("R08", "R18"))
SAFE_PARENT_DESCRIPTOR = "reference"
SAFE_PAIR_DESCRIPTOR = "trajectory"
TIME_MAPPING_NAME = "noise_to_parent_actual_time"
REFERENCE_CLOCK_POLICY = "same_frame_clock_preserve_explicit_noise_mapping"
_SAFE_ID = re.compile(r"^[A-Za-z0-9_.-]+$")
_MEASURED_ROLLOUT_FILES = frozenset((
    "rollout_state.npz", "physics_states.npz", "physics_contacts.npz",
    "terrain_contact_events.npz", "actual50.npz", "actual200.npz",
    "native_rollout_fk.npz",
))


class PbfmDataError(ValueError):
    """A PBFM metadata or payload violates the declared data contract."""


class DescriptorError(PbfmDataError):
    """A required payload descriptor is absent, malformed, or has bad bytes."""


def sha256_file(path: str | os.PathLike[str]) -> str:
    """Hash a file without loading it into memory."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _require_descriptor(descriptor: Any, role: str) -> dict[str, Any]:
    if not isinstance(descriptor, Mapping):
        raise DescriptorError(f"{role} descriptor must be an object")
    missing = [key for key in ("path", "sha256", "bytes") if key not in descriptor]
    if missing:
        raise DescriptorError(f"{role} descriptor lacks {', '.join(missing)}")
    path, sha, size = descriptor["path"], descriptor["sha256"], descriptor["bytes"]
    if not isinstance(path, str) or not path:
        raise DescriptorError(f"{role} descriptor has an invalid path")
    if not isinstance(sha, str) or len(sha) != 64:
        raise DescriptorError(f"{role} descriptor has an invalid sha256")
    try:
        int(size)
    except (TypeError, ValueError) as error:
        raise DescriptorError(f"{role} descriptor has invalid bytes") from error
    if int(size) < 0:
        raise DescriptorError(f"{role} descriptor has negative bytes")
    return {"path": path, "sha256": sha.lower(), "bytes": int(size)}


def resolve_descriptor_path(
    descriptor: Mapping[str, Any], workspace: str | os.PathLike[str]
) -> Path:
    """Resolve a workspace-relative descriptor without searching for a fallback."""
    safe = _require_descriptor(descriptor, "payload")
    path = Path(safe["path"])
    return path if path.is_absolute() else Path(workspace) / path


def _reject_measured_rollout(descriptor: Mapping[str, Any], role: str) -> None:
    path = Path(descriptor["path"])
    if path.name in _MEASURED_ROLLOUT_FILES or (
        role == "reference" and any(part in ("actual", "rollout") for part in path.parts)
    ):
        raise DescriptorError(f"{role} may not read an actual/rollout descriptor: {path}")


def _check_payload(descriptor: Mapping[str, Any], workspace: str | os.PathLike[str],
                   verify_sha256: bool) -> Path:
    path = resolve_descriptor_path(descriptor, workspace)
    if verify_sha256:
        if not path.is_file():
            raise DescriptorError(f"payload does not exist: {path}")
        actual_bytes = path.stat().st_size
        if actual_bytes != int(descriptor["bytes"]):
            raise DescriptorError(
                f"payload byte count changed: {path} "
                f"({actual_bytes} != {descriptor['bytes']})"
            )
        actual_sha = sha256_file(path)
        if actual_sha != descriptor["sha256"].lower():
            raise DescriptorError(
                f"payload SHA256 changed: {path} "
                f"({actual_sha} != {descriptor['sha256']})"
            )
    return path


def _read_jsonl(path: str | os.PathLike[str]) -> Iterable[dict[str, Any]]:
    with Path(path).open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                raise PbfmDataError(f"blank JSONL line {line_number} in {path}")
            try:
                row = json.loads(line)
            except json.JSONDecodeError as error:
                raise PbfmDataError(
                    f"invalid JSONL line {line_number} in {path}: {error}"
                ) from error
            if not isinstance(row, dict):
                raise PbfmDataError(f"JSONL line {line_number} in {path} is not an object")
            yield row


def _write_jsonl(path: Path, rows: Iterable[Mapping[str, Any]]) -> None:
    with path.open("x", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, sort_keys=True, separators=(",", ":")) + "\n")


def _canonical_digest(rows: Iterable[Mapping[str, Any]]) -> str:
    digest = hashlib.sha256()
    for row in rows:
        encoded = json.dumps(row, sort_keys=True, separators=(",", ":")).encode()
        digest.update(encoded)
        digest.update(b"\n")
    return digest.hexdigest()


def _resolve_workspace(
    dataset: str | os.PathLike[str],
    workspace: str | os.PathLike[str] | None,
    dataset_info: Mapping[str, Any],
) -> Path:
    if workspace is not None:
        return Path(workspace)
    relative = dataset_info.get("workspace_relative_root")
    if not isinstance(relative, str) or not relative:
        raise PbfmDataError(
            "workspace is required when dataset_info has no workspace_relative_root"
        )
    return Path(dataset) / relative


def _safe_source_files(dataset_info: Mapping[str, Any]) -> dict[str, Any]:
    files = dataset_info.get("payload_files", {})
    result = {}
    for name in ("parents.jsonl", "pairs.jsonl"):
        item = files.get(name)
        if not isinstance(item, Mapping):
            raise PbfmDataError(f"dataset_info lacks source descriptor for {name}")
        sha = item.get("sha256")
        size = item.get("bytes")
        if not isinstance(sha, str) or len(sha) != 64:
            raise PbfmDataError(f"dataset_info has invalid SHA256 for {name}")
        try:
            size = int(size)
        except (TypeError, ValueError) as error:
            raise PbfmDataError(f"dataset_info has invalid bytes for {name}") from error
        if size < 0:
            raise PbfmDataError(f"dataset_info has negative bytes for {name}")
        result[name] = {"path": name, "sha256": sha.lower(), "bytes": size}
    return result


def _validate_parent(parent: Mapping[str, Any], parent_index: int) -> tuple[str, dict[str, Any]]:
    parent_id = parent.get("parent_id")
    if not isinstance(parent_id, str) or not parent_id:
        raise PbfmDataError(f"parent row {parent_index} has no parent_id")
    reference = _require_descriptor(parent.get("reference"), f"parent {parent_id}.reference")
    intended = parent.get("intended_reference")
    if intended is not None:
        safe_intended = _require_descriptor(
            intended, f"parent {parent_id}.intended_reference"
        )
        if safe_intended != reference:
            raise PbfmDataError(
                f"parent {parent_id} reference and intended_reference disagree"
            )
    return parent_id, reference


def _reference_record(parent: Mapping[str, Any], reference: Mapping[str, Any],
                      split_group_id: str | None) -> dict[str, Any]:
    parent_id = parent["parent_id"]
    parent_group = parent.get("split_group_id")
    if parent_group is not None and split_group_id is not None and parent_group != split_group_id:
        raise PbfmDataError(f"parent {parent_id} has a different split group")
    if parent.get("split") not in (None, "train"):
        raise PbfmDataError(f"parent {parent_id} is not in train split")
    forbidden = sorted(
        role for role in (
            "actual50", "actual200", "contacts", "events", "selected_actual50",
            "selected_actual200", "actual_contacts", "terrain_contact_events",
        )
        if role in parent
    )
    lineage = {
        key: parent.get(key)
        for key in (
            "source_case_id", "source_lineage", "original_record_canonical_sha256",
            "style", "stored_quality", "split_group_id",
        )
        if key in parent
    }
    return {
        "id": parent_id,
        "parent_id": parent_id,
        "split": "train",
        "source": dict(reference),
        "source_field": SAFE_PARENT_DESCRIPTOR,
        "lineage": lineage,
        "forbidden_descriptor_roles_present": forbidden,
    }


def _noise_record(pair: Mapping[str, Any], pair_index: int) -> dict[str, Any]:
    parent_id = pair.get("parent_id")
    variant_id = pair.get("variant_id")
    if not isinstance(parent_id, str) or not parent_id:
        raise PbfmDataError(f"pair row {pair_index} has no parent_id")
    if not isinstance(variant_id, str) or not variant_id:
        raise PbfmDataError(f"pair row {pair_index} has no variant_id")
    if pair.get("accepted") is not True:
        raise PbfmDataError(f"pair {parent_id}/{variant_id} is not accepted")
    if pair.get("split") != "train":
        raise PbfmDataError(f"pair {parent_id}/{variant_id} is not in train split")
    mode = pair.get("representation_mode")
    if mode not in FULL_STATE_MODES | TARGET_ONLY_MODES:
        raise PbfmDataError(f"pair {parent_id}/{variant_id} has unknown mode {mode!r}")
    if mode == TARGET_ONLY_MODE and variant_id not in TARGET_ONLY_VARIANTS:
        raise PbfmDataError(
            f"pair {parent_id}/{variant_id} is target-only but not R08/R18"
        )
    if variant_id in TARGET_ONLY_VARIANTS and mode != TARGET_ONLY_MODE:
        raise PbfmDataError(
            f"pair {parent_id}/{variant_id} must remain target-only"
        )
    trajectory = _require_descriptor(
        pair.get(SAFE_PAIR_DESCRIPTOR),
        f"pair {parent_id}/{variant_id}.trajectory",
    )
    metadata = _require_descriptor(
        pair.get("metadata"), f"pair {parent_id}/{variant_id}.metadata"
    )
    condition_only = mode == TARGET_ONLY_MODE
    mapping_field = (
        "clean_time_at_noisy_s" if variant_id.startswith("P")
        else "time_clean_at_noisy_sec"
    )
    valid_field = (
        "noisy_to_clean_valid" if variant_id.startswith("P")
        else "noisy_pair_valid_mask"
    )
    return {
        "id": f"{parent_id}/{variant_id}",
        "parent_id": parent_id,
        "variant_id": variant_id,
        "split": "train",
        "split_group_id": pair.get("split_group_id"),
        "representation_mode": mode,
        "category": "condition_only" if condition_only else "full_joint_root_pose",
        "condition_only": condition_only,
        "noise_input_only": True,
        "noise_is_ground_truth": False,
        "direct_clean_target_claim": False,
        "source": trajectory,
        "source_field": SAFE_PAIR_DESCRIPTOR,
        "metadata_source": metadata,
        "time_mapping": {
            "name": TIME_MAPPING_NAME,
            "source_field": mapping_field,
            "valid_mask_field": valid_field,
            "reference_clock_policy": REFERENCE_CLOCK_POLICY,
            "preserve_original_values": True,
        },
        "lineage_fingerprints": {
            "source_fingerprint_sha256": pair.get("source_fingerprint_sha256"),
            "data_fingerprint_sha256": pair.get("data_fingerprint_sha256"),
        },
    }


def _verify_source_metadata(dataset: Path, source_files: Mapping[str, Any]) -> None:
    for name, descriptor in source_files.items():
        path = dataset / name
        if not path.is_file():
            raise DescriptorError(f"dataset metadata does not exist: {path}")
        if path.stat().st_size != descriptor["bytes"]:
            raise DescriptorError(f"dataset metadata byte count changed: {path}")
        if sha256_file(path) != descriptor["sha256"]:
            raise DescriptorError(f"dataset metadata SHA256 changed: {path}")


def _collect_index(
    dataset: str | os.PathLike[str],
    workspace: str | os.PathLike[str] | None,
) -> tuple[Path, dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    dataset = Path(dataset)
    info_path = dataset / "dataset_info.json"
    if not info_path.is_file():
        raise PbfmDataError(f"missing dataset_info.json: {info_path}")
    dataset_info = json.loads(info_path.read_text(encoding="utf-8"))
    if dataset_info.get("complete") is not True:
        raise PbfmDataError("dataset_info is not marked complete")
    workspace_path = _resolve_workspace(dataset, workspace, dataset_info)
    source_files = _safe_source_files(dataset_info)
    split_group_id = dataset_info.get("split_group_id")

    parents: dict[str, dict[str, Any]] = {}
    references: list[dict[str, Any]] = []
    for row_index, parent in enumerate(_read_jsonl(dataset / "parents.jsonl"), 1):
        parent_id, reference = _validate_parent(parent, row_index)
        if parent_id in parents:
            raise PbfmDataError(f"duplicate parent_id: {parent_id}")
        parents[parent_id] = parent
        references.append(_reference_record(parent, reference, split_group_id))

    noise: list[dict[str, Any]] = []
    seen_pairs: set[tuple[str, str]] = set()
    for row_index, pair in enumerate(_read_jsonl(dataset / "pairs.jsonl"), 1):
        record = _noise_record(pair, row_index)
        key = (record["parent_id"], record["variant_id"])
        if key in seen_pairs:
            raise PbfmDataError(f"duplicate pair: {key[0]}/{key[1]}")
        if record["parent_id"] not in parents:
            raise PbfmDataError(f"pair references missing parent: {record['parent_id']}")
        if (record["split_group_id"] is not None and split_group_id is not None
                and record["split_group_id"] != split_group_id):
            raise PbfmDataError(f"pair {record['id']} has a different split group")
        seen_pairs.add(key)
        noise.append(record)

    if int(dataset_info.get("parent_count", -1)) != len(references):
        raise PbfmDataError(
            f"parent count mismatch: {len(references)} != {dataset_info.get('parent_count')}"
        )
    if int(dataset_info.get("total_pair_count", -1)) != len(noise):
        raise PbfmDataError(
            f"pair count mismatch: {len(noise)} != {dataset_info.get('total_pair_count')}"
        )
    if int(dataset_info.get("validation_parent_count", -1)) != 0:
        raise PbfmDataError("PBFM parent validation count must be zero")
    if int(dataset_info.get("test_parent_count", -1)) != 0:
        raise PbfmDataError("PBFM parent test count must be zero")

    full_state = sum(not row["condition_only"] for row in noise)
    condition_only = len(noise) - full_state
    plain_full_state = sum(
        row["representation_mode"] == FULL_STATE_MODE for row in noise
    )
    with_targets = sum(
        row["representation_mode"] == FULL_STATE_WITH_TARGETS_MODE for row in noise
    )
    counts = {
        "references": len(references),
        "noise": len(noise),
        "full_state": full_state,
        "full_joint_root_pose": plain_full_state,
        "joint_root_pose_with_targets": with_targets,
        "condition_only": condition_only,
        "target_only": condition_only,
        "rollout_selected": 0,
    }
    index = {
        "schema": INDEX_SCHEMA,
        "complete": True,
        "dataset": {
            "path": str(dataset),
            "schema": dataset_info.get("schema"),
            "run_contract_sha256": dataset_info.get("run_contract_sha256"),
            "workspace": str(workspace_path),
            "workspace_relative_root": dataset_info.get("workspace_relative_root"),
            "split_group_id": split_group_id,
            "sample_hz": dataset_info.get("sample_hz"),
            "quaternion_order": dataset_info.get("quaternion_order"),
            "source_files": dict(source_files),
        },
        "counts": counts,
        "categories": {
            "reference": "clean_original_reference_only",
            "full_joint_root_pose": (
                "noise_input_only; not direct clean target and not ground truth"
            ),
            "condition_only": (
                "body targets only; joint/root history is intentionally absent"
            ),
            "rollout": "excluded: selected_actual and measured rollout descriptors "
                       "are never opened",
        },
        "time_contract": {
            "mapping_name": TIME_MAPPING_NAME,
            "reference_clock_policy": REFERENCE_CLOCK_POLICY,
            "time_warp_is_preserved": True,
            "same_frame_clock_assumption": (
                "Noise mapping values must be range-checked before an explicit "
                "reference lookup. Loading never realigns the mapping."
            ),
        },
        "payloads": {
            "references": "references.jsonl",
            "noise": "noise.jsonl",
            "reference_export": "robot/",
            "prepare_manifest": "manifest.json",
        },
        "integrity": {
            "metadata_sha256_verified": False,
            "payload_sha256_verified": False,
            "payload_verification_scope": "references_and_noise_only",
        },
    }
    index["integrity"]["references_digest_sha256"] = _canonical_digest(references)
    index["integrity"]["noise_digest_sha256"] = _canonical_digest(noise)
    return workspace_path, index, references, noise


def _verify_one(task: tuple[str, Mapping[str, Any], str]) -> str:
    identifier, descriptor, workspace = task
    _check_payload(descriptor, workspace, verify_sha256=True)
    return identifier


def _verify_payloads(
    references: Sequence[Mapping[str, Any]],
    noise: Sequence[Mapping[str, Any]],
    workspace: str | os.PathLike[str],
    workers: int,
) -> None:
    tasks = [
        (row["id"], row["source"], str(workspace)) for row in references
    ] + [
        (row["id"], row["source"], str(workspace)) for row in noise
    ]
    if workers == 1:
        for task in tasks:
            _verify_one(task)
        return
    with ProcessPoolExecutor(
        max_workers=workers, mp_context=multiprocessing.get_context("spawn")
    ) as pool:
        for _ in pool.map(_verify_one, tasks, chunksize=32):
            pass


def build_index(
    dataset: str | os.PathLike[str],
    output: str | os.PathLike[str],
    workspace: str | os.PathLike[str] | None = None,
    *,
    verify_files: bool = False,
    workers: int = 1,
) -> dict[str, Any]:
    """Build a metadata index, optionally hashing references and noise once.

    Metadata-only mode never stats or opens a payload.  ``verify_files`` hashes
    every reference and noise trajectory and rejects any missing or changed
    bytes.  No rollout descriptor is included in the task list.
    """
    if workers < 1:
        raise ValueError("workers must be at least 1")
    dataset_path = Path(dataset)
    output_path = Path(output)
    workspace_path, index, references, noise = _collect_index(dataset_path, workspace)
    if verify_files:
        _verify_source_metadata(dataset_path, index["dataset"]["source_files"])
        _verify_payloads(references, noise, workspace_path, workers)
        index["integrity"]["metadata_sha256_verified"] = True
        index["integrity"]["payload_sha256_verified"] = True

    output_path.mkdir(parents=True, exist_ok=False)
    _write_jsonl(output_path / "references.jsonl", references)
    _write_jsonl(output_path / "noise.jsonl", noise)
    (output_path / "index.json").write_text(
        json.dumps(index, sort_keys=True, indent=2) + "\n", encoding="utf-8"
    )
    return index


build_pbfm_index = build_index


def _string_vector(value: np.ndarray, field: str) -> list[str]:
    array = np.asarray(value)
    if array.ndim != 1:
        raise PbfmDataError(f"{field} must be one-dimensional")
    return [str(item) for item in array.tolist()]


def _require_shape(data: Mapping[str, np.ndarray], field: str,
                   shape: tuple[int | None, ...]) -> np.ndarray:
    if field not in data:
        raise PbfmDataError(f"missing required field {field}")
    value = np.asarray(data[field])
    if value.ndim != len(shape):
        raise PbfmDataError(f"{field} has rank {value.ndim}, expected {len(shape)}")
    for actual, expected in zip(value.shape, shape):
        if expected is not None and actual != expected:
            raise PbfmDataError(
                f"{field} has shape {value.shape}, expected {shape}"
            )
    return value


def _joint_permutation(names: Sequence[str]) -> np.ndarray:
    if len(names) != len(JOINT_NAMES) or set(names) != set(JOINT_NAMES):
        missing = sorted(set(JOINT_NAMES) - set(names))
        extra = sorted(set(names) - set(JOINT_NAMES))
        raise PbfmDataError(
            f"joint_names do not match Skeleton.JOINT_NAMES; "
            f"missing={missing}, extra={extra}"
        )
    lookup = {name: index for index, name in enumerate(names)}
    return np.asarray([lookup[name] for name in JOINT_NAMES], dtype=np.int64)


def read_reference(
    descriptor: Mapping[str, Any],
    workspace: str | os.PathLike[str],
    *,
    verify_sha256: bool = True,
) -> dict[str, Any]:
    """Read and validate an original clean ``reference`` payload.

    The descriptor must be the parent's ``reference`` object.  There is no
    fallback to ``intended_reference``, selected actuals, or rollout states.
    """
    safe = _require_descriptor(descriptor, "reference")
    _reject_measured_rollout(safe, "reference")
    path = _check_payload(safe, workspace, verify_sha256)
    try:
        with np.load(path, allow_pickle=False) as archive:
            data = {key: archive[key] for key in archive.files}
    except (OSError, ValueError) as error:
        raise PbfmDataError(f"invalid reference NPZ {path}: {error}") from error
    missing = sorted(REFERENCE_FIELDS - set(data))
    if missing:
        raise PbfmDataError(f"reference {path} lacks {', '.join(missing)}")

    time = _require_shape(data, "time_sec", (None,))
    frames = len(time)
    if frames == 0 or not np.all(np.diff(time) > 0):
        raise PbfmDataError("reference time_sec must be non-empty and strictly increasing")
    fps = float(np.asarray(data["fps"]).reshape(()))
    if not np.isfinite(fps) or fps <= 0:
        raise PbfmDataError("reference fps must be positive and finite")
    names = _string_vector(data["joint_names"], "joint_names")
    order = _joint_permutation(names)
    joint_pos = _require_shape(data, "joint_pos", (frames, len(JOINT_NAMES)))
    root_pos = _require_shape(data, "root_pos_w", (frames, 3))
    root_quat = _require_shape(data, "root_quat_xyzw", (frames, 4))
    body_pos = _require_shape(data, "body_pos_w", (frames, 31, 3))
    body_quat = _require_shape(data, "body_quat_xyzw", (frames, 31, 4))
    body_names = _string_vector(data["body_names"], "body_names")
    if len(body_names) != 31 or "base_link" not in body_names:
        raise PbfmDataError("reference body_names must contain base_link among 31 bodies")
    contacts = _require_shape(data, "planned_contacts", (frames, 2))
    for field, value in (
        ("time_sec", time), ("joint_pos", joint_pos), ("root_pos_w", root_pos),
        ("root_quat_xyzw", root_quat), ("body_pos_w", body_pos),
        ("body_quat_xyzw", body_quat), ("planned_contacts", contacts),
    ):
        if not np.isfinite(value).all():
            raise PbfmDataError(f"reference {field} contains non-finite values")
    quat_norm = np.linalg.norm(root_quat, axis=-1)
    if np.any(quat_norm < 1e-8):
        raise PbfmDataError("reference root_quat_xyzw contains zero quaternions")
    body_norm = np.linalg.norm(body_quat, axis=-1)
    if np.any(body_norm < 1e-8):
        raise PbfmDataError("reference body_quat_xyzw contains zero quaternions")

    result = dict(data)
    result.update(
        time_sec=time.copy(),
        fps=np.asarray(fps),
        joint_names=np.asarray(JOINT_NAMES),
        joint_pos=joint_pos[:, order].copy(),
        root_pos_w=root_pos.copy(),
        root_quat_xyzw=root_quat.copy(),
        body_names=np.asarray(body_names),
        body_pos_w=body_pos.copy(),
        body_quat_xyzw=body_quat.copy(),
        planned_contacts=contacts.copy(),
        source_descriptor=safe,
        source_path=str(path),
        source_fps=fps,
        source_joint_names=names,
        source_body_names=body_names,
    )
    return result


read_pbfm_reference = read_reference


def _slerp_xyzw(first: np.ndarray, second: np.ndarray, fraction: float) -> np.ndarray:
    first = first / np.linalg.norm(first, axis=-1, keepdims=True)
    second = second / np.linalg.norm(second, axis=-1, keepdims=True)
    dot = np.sum(first * second, axis=-1, keepdims=True)
    second = np.where(dot < 0, -second, second)
    dot = np.abs(dot)
    theta = np.arccos(np.clip(dot, -1.0, 1.0))
    sin_theta = np.sin(theta)
    small = sin_theta < 1e-7
    weight_first = np.where(
        small, 1.0 - fraction, np.sin((1.0 - fraction) * theta) / np.maximum(sin_theta, 1e-12)
    )
    weight_second = np.where(
        small, fraction, np.sin(fraction * theta) / np.maximum(sin_theta, 1e-12)
    )
    result = weight_first * first + weight_second * second
    return result / np.linalg.norm(result, axis=-1, keepdims=True)


def _resample_reference(
    reference: Mapping[str, Any], export_fps: float
) -> tuple[dict[str, np.ndarray], float]:
    source_fps = float(reference["source_fps"])
    if export_fps not in (25.0, 50.0):
        raise PbfmDataError("export fps must be 25 or 50")
    if source_fps not in (25.0, 50.0):
        raise PbfmDataError(f"reference source fps must be 25 or 50, got {source_fps}")
    joint_pos = np.asarray(reference["joint_pos"])
    root_pos = np.asarray(reference["root_pos_w"])
    root_quat = np.asarray(reference["root_quat_xyzw"])
    if source_fps == export_fps:
        return {
            "joint_pos": joint_pos.copy(),
            "root_pos_w": root_pos.copy(),
            "root_quat_xyzw": root_quat.copy(),
        }, source_fps

    source_time = np.asarray(reference["time_sec"], dtype=np.float64)
    if len(source_time) == 0:
        raise PbfmDataError("cannot resample an empty reference")
    duration = source_time[-1] - source_time[0]
    frames = int(round(duration * export_fps)) + 1
    target_time = source_time[0] + np.arange(frames, dtype=np.float64) / export_fps
    lower = np.searchsorted(source_time, target_time, side="right") - 1
    lower = np.clip(lower, 0, len(source_time) - 1)
    upper = np.minimum(lower + 1, len(source_time) - 1)
    span = source_time[upper] - source_time[lower]
    fraction = np.divide(
        target_time - source_time[lower], span,
        out=np.zeros_like(target_time), where=span > 0,
    )
    joint = (
        joint_pos[lower] * (1.0 - fraction[:, None])
        + joint_pos[upper] * fraction[:, None]
    )
    fraction = fraction[:, None]
    root = root_pos[lower] * (1.0 - fraction) + root_pos[upper] * fraction
    quat = _slerp_xyzw(root_quat[lower], root_quat[upper], fraction)
    return {"joint_pos": joint, "root_pos_w": root, "root_quat_xyzw": quat}, export_fps


def convert_reference_for_prepare(
    reference: Mapping[str, Any], *, export_fps: float = 50.0
) -> dict[str, np.ndarray]:
    """Create exactly the fields consumed by ``md_pmg.data.prepare``.

    Only the root body is exported.  The source xyzw quaternion is reordered to
    wxyz because this is the convention expected by the prepare converter.
    Full-link FK remains a later ``Skeleton`` operation.
    """
    sampled, fps = _resample_reference(reference, float(export_fps))
    root_quat_xyzw = sampled["root_quat_xyzw"]
    root_quat_wxyz = root_quat_xyzw[:, (3, 0, 1, 2)]
    return {
        "fps": np.asarray(fps, dtype=np.float64),
        "joint_names": np.asarray(JOINT_NAMES),
        "joint_pos": np.asarray(sampled["joint_pos"], dtype=np.float64),
        "body_names": np.asarray(["base_link"]),
        "body_pos_w": np.asarray(sampled["root_pos_w"][:, None, :], dtype=np.float64),
        "body_quat_w": np.asarray(root_quat_wxyz[:, None, :], dtype=np.float64),
    }


# Short compatibility name for callers that describe the operation generically.
reference_to_prepare = convert_reference_for_prepare


def load_noise_input(
    record: Mapping[str, Any],
    workspace: str | os.PathLike[str],
    *,
    verify_sha256: bool = True,
) -> dict[str, Any]:
    """Read one noise descriptor without reading any rollout state.

    Full-state samples require joint and root arrays.  R08/R18 body-target-only
    samples remain condition-only; missing history is represented by absence,
    never by zeros or clean-reference values.  The explicit time map is returned
    verbatim as ``noise_to_parent_actual_time``.
    """
    descriptor = _require_descriptor(record.get("source"), "noise trajectory")
    _reject_measured_rollout(descriptor, "noise trajectory")
    path = _check_payload(descriptor, workspace, verify_sha256)
    try:
        with np.load(path, allow_pickle=False) as archive:
            data = {key: archive[key] for key in archive.files}
    except (OSError, ValueError) as error:
        raise PbfmDataError(f"invalid noise NPZ {path}: {error}") from error

    mode = record.get("representation_mode")
    condition_only = bool(record.get("condition_only")) or mode == TARGET_ONLY_MODE
    if condition_only != (mode == TARGET_ONLY_MODE):
        raise PbfmDataError(f"noise {record.get('id')} has inconsistent condition flag")
    valid_field = record.get("time_mapping", {}).get("valid_mask_field")
    mapping_field = record.get("time_mapping", {}).get("source_field")
    valid_aliases = [name for name in ("noisy_to_clean_valid", "noisy_pair_valid_mask")
                     if name in data]
    mapping_aliases = [name for name in ("clean_time_at_noisy_s", "time_clean_at_noisy_sec")
                       if name in data]
    if len(valid_aliases) != 1:
        raise PbfmDataError(
            f"noise {record.get('id')} must contain exactly one validity mask"
        )
    if len(mapping_aliases) != 1:
        raise PbfmDataError(
            f"noise {record.get('id')} must contain exactly one explicit time map"
        )
    if valid_field is not None and valid_field != valid_aliases[0]:
        raise PbfmDataError(f"noise {record.get('id')} validity field changed")
    if mapping_field is not None and mapping_field != mapping_aliases[0]:
        raise PbfmDataError(f"noise {record.get('id')} time map field changed")

    time = _require_shape(data, "time_sec", (None,))
    mapping = np.asarray(data[mapping_aliases[0]])
    valid = np.asarray(data[valid_aliases[0]])
    if mapping.ndim not in (1, 2):
        raise PbfmDataError(f"noise {record.get('id')} time map has invalid rank")
    if mapping.shape[0] != len(time) or valid.shape != mapping.shape:
        raise PbfmDataError(f"noise {record.get('id')} time-map shapes disagree")
    if not np.isfinite(mapping).all():
        raise PbfmDataError(f"noise {record.get('id')} time map is not finite")

    result: dict[str, Any] = dict(data)
    result.update(
        id=record.get("id"),
        parent_id=record.get("parent_id"),
        variant_id=record.get("variant_id"),
        representation_mode=mode,
        condition_only=condition_only,
        noise_input_only=True,
        noise_is_ground_truth=False,
        time_sec=time.copy(),
        noise_to_parent_actual_time=mapping.copy(),
        noise_valid_mask=valid.copy(),
        time_mapping_field=mapping_aliases[0],
        valid_mask_field=valid_aliases[0],
        time_mapping_preserved=True,
        source_descriptor=descriptor,
        source_path=str(path),
    )
    if condition_only:
        if "joint_pos" in data or "joint_pos_rad" in data:
            raise PbfmDataError(
                f"target-only noise {record.get('id')} unexpectedly contains joint history"
            )
        if "root_pos_w" in data or "root_pos_w_m" in data:
            raise PbfmDataError(
                f"target-only noise {record.get('id')} unexpectedly contains root history"
            )
        if "root_quat_xyzw" in data:
            raise PbfmDataError(
                f"target-only noise {record.get('id')} unexpectedly contains "
                "root quaternion history"
            )
        result["condition_only_targets_preserved"] = True
        return result

    joint_field = "joint_pos" if "joint_pos" in data else (
        "joint_pos_rad" if "joint_pos_rad" in data else None
    )
    root_field = "root_pos_w" if "root_pos_w" in data else (
        "root_pos_w_m" if "root_pos_w_m" in data else None
    )
    missing = []
    if joint_field is None:
        missing.append("joint_pos or joint_pos_rad")
    if root_field is None:
        missing.append("root_pos_w or root_pos_w_m")
    if "joint_names" not in data:
        missing.append("joint_names")
    if "root_quat_xyzw" not in data:
        missing.append("root_quat_xyzw")
    if missing:
        raise PbfmDataError(
            f"full history noise {record.get('id')} lacks {', '.join(missing)}"
        )
    names = _string_vector(data["joint_names"], "joint_names")
    order = _joint_permutation(names)
    joint = _require_shape(data, joint_field, (len(time), len(JOINT_NAMES)))
    root = _require_shape(data, root_field, (len(time), 3))
    quat = _require_shape(data, "root_quat_xyzw", (len(time), 4))
    for field, value in (
        ("joint history", joint), ("root history", root), ("root quaternion", quat),
    ):
        if not np.isfinite(value).all():
            raise PbfmDataError(f"noise {record.get('id')} {field} is not finite")
    result.update(
        joint_names=np.asarray(JOINT_NAMES),
        joint_pos_rad=joint[:, order].copy(),
        root_pos_w=root.copy(),
        root_quat_xyzw=quat.copy(),
        source_joint_names=names,
    )
    return result


# Concise aliases used by the index script and downstream callers.
read_noise = load_noise_input
load_noise = load_noise_input
read_noise_input = load_noise_input


def reference_indices_for_noise(
    reference: Mapping[str, Any],
    noise: Mapping[str, Any],
    *,
    tolerance_sec: float = 1e-6,
) -> np.ndarray:
    """Explicitly map noise times to same-clock reference indices.

    This helper is opt-in.  It validates that every used mapping value is inside
    the reference time range and preserves R17 time warps.  Loading noise never
    calls this function or silently assumes identity alignment.
    """
    reference_time = np.asarray(reference["time_sec"], dtype=np.float64)
    mapping = np.asarray(
        noise["noise_to_parent_actual_time"], dtype=np.float64
    )
    valid = np.asarray(noise["noise_valid_mask"], dtype=bool)
    if mapping.shape != valid.shape:
        raise PbfmDataError("noise mapping and validity mask shapes disagree")
    flat_mapping = mapping.reshape(-1)
    flat_valid = valid.reshape(-1)
    used = flat_mapping[flat_valid]
    if len(reference_time) == 0:
        raise PbfmDataError("reference time_sec is empty")
    if np.any(used < reference_time[0] - tolerance_sec) or np.any(
        used > reference_time[-1] + tolerance_sec
    ):
        raise PbfmDataError("noise time mapping is outside the reference clock range")
    lower = np.searchsorted(reference_time, used, side="right") - 1
    lower = np.clip(lower, 0, len(reference_time) - 1)
    upper = np.minimum(lower + 1, len(reference_time) - 1)
    lower_distance = np.abs(reference_time[lower] - used)
    upper_distance = np.abs(reference_time[upper] - used)
    nearest = np.where(upper_distance < lower_distance, upper, lower)
    if np.any(np.abs(reference_time[nearest] - used) > tolerance_sec):
        raise PbfmDataError("noise time map has no matching reference clock sample")
    result = np.full(flat_mapping.shape, -1, dtype=np.int64)
    result[flat_valid] = nearest
    return result.reshape(mapping.shape)


def _export_one(task: tuple[Mapping[str, Any], str, str, float, bool]) -> dict[str, Any]:
    record, workspace, output, export_fps, verify_sha256 = task
    parent_id = record["id"]
    if not _SAFE_ID.fullmatch(parent_id):
        raise PbfmDataError(f"unsafe parent id for export filename: {parent_id}")
    reference = read_reference(
        record["source"], workspace, verify_sha256=verify_sha256
    )
    payload = convert_reference_for_prepare(reference, export_fps=export_fps)
    path = Path(output) / "robot" / f"{parent_id}.npz"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as stream:
        np.savez(stream, **payload)
    return {
        "id": parent_id,
        "path": str(path.resolve()),
        "relative_path": f"robot/{parent_id}.npz",
        "split": "train",
        "frames": int(payload["joint_pos"].shape[0]),
        "source": dict(record["source"]),
        "source_field": record["source_field"],
        "source_sha256": record["source"]["sha256"],
        "source_fps": float(reference["source_fps"]),
        "export_fps": float(export_fps),
        "lineage": record.get("lineage", {}),
        "bytes": path.stat().st_size,
        "cache_sha256": sha256_file(path),
        "prepare_contract": {
            "joint_names": "Skeleton.JOINT_NAMES",
            "body_names": ["base_link"],
            "root_quaternion_fields": ["body_quat_w"],
            "root_quaternion_order": "wxyz",
            "full_link_fk": "deferred_to_existing_Skeleton",
        },
    }


def export_references(
    output: str | os.PathLike[str],
    workspace: str | os.PathLike[str],
    references: Sequence[Mapping[str, Any]],
    *,
    fps: float = 50.0,
    workers: int = 1,
    verify_sha256: bool = True,
    index: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Convert references into prepare-compatible robot NPZ files and a manifest."""
    if fps not in (25.0, 50.0):
        raise ValueError("fps must be 25 or 50")
    if workers < 1:
        raise ValueError("workers must be at least 1")
    output_path = Path(output)
    tasks = [
        (row, str(workspace), str(output_path), float(fps), verify_sha256)
        for row in references
    ]
    if workers == 1:
        rows = [_export_one(task) for task in tasks]
    else:
        with ProcessPoolExecutor(
            max_workers=workers, mp_context=multiprocessing.get_context("spawn")
        ) as pool:
            rows = list(pool.map(_export_one, tasks, chunksize=4))
    manifest = {
        "schema": EXPORT_SCHEMA,
        "complete": len(rows) == len(references),
        "fps": int(fps),
        "joint_names": list(JOINT_NAMES),
        "counts": {
            "references": len(rows),
            "train": len(rows),
            "validation": 0,
            "test": 0,
        },
        "source_index_schema": index.get("schema") if index else None,
        "source_index_sha256": (
            hashlib.sha256(
                json.dumps(index, sort_keys=True, separators=(",", ":")).encode()
            ).hexdigest() if index else None
        ),
        "train": rows,
        "validation": [],
        "test": [],
        "notes": [
            "Only original reference payloads were read.",
            "No rollout state or measured contact payload was read.",
            "Only base_link pose is exported; full-link FK is computed later.",
        ],
    }
    manifest_path = output_path / "manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, sort_keys=True, indent=2) + "\n", encoding="utf-8"
    )
    return manifest


export_pbfm_references = export_references


def _load_index_rows(output: str | os.PathLike[str]) -> tuple[
    dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]
]:
    output = Path(output)
    index = json.loads((output / "index.json").read_text(encoding="utf-8"))
    references = list(_read_jsonl(output / "references.jsonl"))
    noise = list(_read_jsonl(output / "noise.jsonl"))
    return index, references, noise


def verify_index(
    output: str | os.PathLike[str],
    *,
    workers: int = 1,
) -> dict[str, Any]:
    """Hash only indexed references and noise trajectories, never rollouts."""
    index, references, noise = _load_index_rows(output)
    if index.get("schema") != INDEX_SCHEMA:
        raise PbfmDataError(f"unexpected index schema: {index.get('schema')}")
    workspace = index["dataset"]["workspace"]
    _verify_source_metadata(Path(index["dataset"]["path"]), index["dataset"]["source_files"])
    _verify_payloads(references, noise, workspace, workers)
    index["integrity"]["metadata_sha256_verified"] = True
    index["integrity"]["payload_sha256_verified"] = True
    (Path(output) / "index.json").write_text(
        json.dumps(index, sort_keys=True, indent=2) + "\n", encoding="utf-8"
    )
    return index


def build_and_export(
    dataset: str | os.PathLike[str],
    workspace: str | os.PathLike[str] | None,
    output: str | os.PathLike[str],
    *,
    export_reference_files: bool = False,
    fps: float = 50.0,
    workers: int = 1,
    verify_files: bool = False,
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    """Build the index and optionally export reference files in one invocation."""
    index = build_index(
        dataset, output, workspace,
        verify_files=verify_files, workers=workers,
    )
    _, references, _ = _load_index_rows(output)
    manifest = None
    if export_reference_files:
        manifest = export_references(
            output, index["dataset"]["workspace"], references,
            fps=fps, workers=workers,
            verify_sha256=not verify_files, index=index,
        )
    return index, manifest
