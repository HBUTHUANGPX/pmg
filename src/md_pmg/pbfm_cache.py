"""Reference-only PBFM motion, terrain, support, and ERP cache preparation.

The PBFM index supplies clean ``reference`` descriptors and an explicit terrain
JSON.  Rollout/actual descriptors are never part of this module's inputs.  A
process owns one deterministic rank shard, keeps one terrain BVH and one robot
visual BVH resident, computes exact 50 Hz FK once, and writes resumable atomic
clip/ERP receipts.  Finalization is a metadata-only, non-destructive merge.
"""
from __future__ import annotations

from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile
import time

import numpy as np
import torch

from md_mogen.erp_cache import (
    SENSOR_FILES,
    _atomic,
    digest,
    json_digest,
    sensor_directory,
    tensor_digest,
    robot_visuals,
)

from .data import observation_indices
from .geometry import support_query
from .pbfm_data import PbfmDataError, _read_jsonl, read_reference
from .sampling import classify_motion
from .skeleton import JOINT_NAMES, Skeleton
from .stair_audit import classify as audit_motion


PREPARE_SCHEMA = "md_pmg.pbfm_cache_prepare.v1"
MOTION_SCHEMA = "md_pmg.positions.v3"
ERP_SCHEMA = "md_mogen.erp.v1"
ERP_REQUIRED_KEYS = (
    "depth", "valid", "occluded", "frame", "camera_position",
    "camera_rotation", "source_identity", "urdf_sha256",
    "calibration_identity", "view", "schema", "content_sha256",
)


class PbfmCacheError(ValueError):
    """A PBFM cache operation would violate source or output identity."""


def _resolved(path):
    return Path(path).expanduser().resolve()


def _load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _is_within(path, parent):
    path, parent = _resolved(path), _resolved(parent)
    return path == parent or path.is_relative_to(parent)


def _json_safe(value):
    return json.loads(json.dumps(value, sort_keys=True, allow_nan=False))


def _box_geometry(box, owner):
    """Return one exact closed box mesh and its six outward planes."""
    import trimesh

    try:
        center = np.asarray(box["center_m"], dtype=np.float64)
        size = np.asarray(box["size_m"], dtype=np.float64)
        yaw = float(box.get("yaw_rad", 0.0))
    except (KeyError, TypeError, ValueError) as error:
        raise PbfmCacheError(f"Invalid terrain box: {box!r}") from error
    if center.shape != (3,) or size.shape != (3,):
        raise PbfmCacheError(f"Box center/size must have three values: {box!r}")
    if not np.isfinite(center).all() or not np.isfinite(size).all():
        raise PbfmCacheError(f"Box center/size must be finite: {box!r}")
    if (size <= 0).any() or not math.isfinite(yaw):
        raise PbfmCacheError(f"Box size must be positive and yaw finite: {box!r}")

    mesh = trimesh.creation.box(extents=size)
    rotation = trimesh.transformations.rotation_matrix(yaw, (0.0, 0.0, 1.0))
    mesh.apply_transform(rotation)
    mesh.apply_translation(center)
    triangles = np.asarray(mesh.triangles, dtype=np.float32)
    if triangles.shape != (12, 3, 3) or not np.isfinite(triangles).all():
        raise PbfmCacheError(f"Trimesh did not produce a closed box: {box!r}")

    normals = np.cross(
        triangles[:, 1] - triangles[:, 0],
        triangles[:, 2] - triangles[:, 0],
    )
    lengths = np.linalg.norm(normals, axis=-1)
    if (lengths < 1e-10).any():
        raise PbfmCacheError(f"Degenerate box triangle: {box!r}")
    normals /= lengths[:, None]
    offsets = -(normals * triangles[:, 0]).sum(-1)
    candidates = np.concatenate((normals, offsets[:, None]), axis=-1)
    unique = np.unique(np.round(candidates, decimals=6), axis=0)
    if len(unique) != 6:
        raise PbfmCacheError(f"Expected six box planes, got {len(unique)}: {box!r}")
    return torch.from_numpy(triangles.reshape(-1, 3, 3)), torch.from_numpy(unique.astype(np.float32))


def load_pbfm_scene(path, *, floor_height=None):
    """Convert the PBFM box terrain JSON into exact static support geometry.

    Boxes are individual closed components with owners ``1..N``.  The shared
    floor is owner ``0``.  No convex hull or bridge is constructed between
    boxes, so a real floor gap remains a gap.
    """
    path = _resolved(path)
    raw = path.read_bytes()
    data = json.loads(raw)
    if data.get("units", "m") not in ("m", "meter", "meters"):
        raise PbfmCacheError(f"Terrain units must be metres: {data.get('units')!r}")
    if str(data.get("up_axis", "Z")).upper() != "Z":
        raise PbfmCacheError("Terrain must be Z-up")
    declared_floor = data.get("ground_z_m", data.get("floor_z_m", 0.0))
    floor = float(declared_floor if floor_height is None else floor_height)
    if not math.isfinite(floor):
        raise PbfmCacheError("Terrain floor must be finite")
    boxes = data.get("boxes")
    if not isinstance(boxes, list):
        raise PbfmCacheError("Terrain JSON must contain a boxes list")

    triangles, owners, planes = [], [], []
    bounds = []
    for owner, box in enumerate(boxes, 1):
        box_triangles, box_planes = _box_geometry(box, owner)
        triangles.append(box_triangles)
        owners.append(torch.full((len(box_triangles),), owner, dtype=torch.long))
        planes.append(box_planes)
        center = np.asarray(box["center_m"], dtype=np.float64)
        size = np.asarray(box["size_m"], dtype=np.float64)
        half_xy = np.linalg.norm(size[:2]) * 0.5
        bounds.append((center[:2] - half_xy, center[:2] + half_xy))
    if bounds:
        low = np.min([item[0] for item in bounds], axis=0) - 1.0
        high = np.max([item[1] for item in bounds], axis=0) + 1.0
    else:
        low, high = np.asarray((-10.0, -10.0)), np.asarray((10.0, 10.0))
    floor_triangles = torch.tensor(
        (
            ((low[0], low[1], floor), (high[0], low[1], floor), (high[0], high[1], floor)),
            ((low[0], low[1], floor), (high[0], high[1], floor), (low[0], high[1], floor)),
        ),
        dtype=torch.float32,
    )
    triangles.insert(0, floor_triangles)
    owners.insert(0, torch.zeros(2, dtype=torch.long))
    scene_sha = hashlib.sha256(raw).hexdigest()
    return {
        "triangles": torch.cat(triangles),
        "triangle_owners": torch.cat(owners),
        "planes": planes,
        "floor": floor,
        "excluded": 0,
        "source": str(path),
        "source_sha256": scene_sha,
        "scene_sha256": scene_sha,
        "geometry": "closed_boxes_plus_shared_floor",
        "box_owners": list(range(1, len(boxes) + 1)),
    }


def scene_identity(scene):
    return {
        "kind": "pbfm_terrain_json",
        "scene_sha256": scene["scene_sha256"],
        "terrain_json": scene["source"],
        "terrain_sha256": scene["source_sha256"],
    }


def reference_source_identity(record, scene, reference_path):
    """Describe only the clean reference payload and its terrain JSON."""
    return {
        "kind": "pbfm_original_reference",
        "reference": str(_resolved(reference_path)),
        "reference_sha256": record["source"]["sha256"].lower(),
        "scene_sha256": scene["scene_sha256"],
        "scene": scene_identity(scene),
        "source_field": record.get("source_field", "reference"),
    }


def _sensor_identity(sensor_dir=None):
    root = sensor_directory(sensor_dir)
    result = {}
    for name in SENSOR_FILES:
        path = root / f"{name}.py"
        if not path.is_file():
            raise FileNotFoundError(f"Missing standalone ERP sensor module: {path}")
        result[name] = digest(path)
    return result


def _first_sidecar(erp_manifest_path, erp_manifest):
    records = erp_manifest.get("records", [])
    for row in records:
        for entry in (row, *row.get("variants", [])):
            cache = Path(entry.get("cache", ""))
            path = cache if cache.is_absolute() else Path(erp_manifest_path).parent / cache
            if path.is_file():
                return torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    return None


def load_base_erp_contract(base_erp_manifest, *, sensor_dir=None):
    """Load and verify the immutable sensor/view contract from base head-29 ERP."""
    path = _resolved(base_erp_manifest)
    manifest = _load_json(path)
    if manifest.get("schema") != ERP_SCHEMA:
        raise PbfmCacheError(f"Unsupported base ERP schema: {manifest.get('schema')!r}")
    contract = copy.deepcopy(manifest.get("contract", {}))
    sensors = contract.get("sensors")
    if not isinstance(sensors, dict) or not sensors:
        raise PbfmCacheError("Base ERP manifest has no sensor calibration hashes")
    current_sensors = _sensor_identity(sensor_dir)
    if sensors != current_sensors:
        raise PbfmCacheError("Base ERP sensor hashes differ from currently loaded sensor sources")
    calibration = contract.get("calibration_identity", sensors)
    if calibration != sensors:
        raise PbfmCacheError("Base ERP calibration identity and sensor hashes disagree")

    sample = _first_sidecar(path, manifest)
    view = contract.get("view")
    sidecar_calibration = None
    if sample is not None:
        sidecar_calibration = sample.get("calibration_identity")
        sidecar_view = sample.get("view")
        if sidecar_calibration is not None and sidecar_calibration != calibration:
            raise PbfmCacheError("Base ERP sidecar calibration differs from its manifest")
        if view is None:
            view = sidecar_view
        elif sidecar_view is not None and sidecar_view != view:
            raise PbfmCacheError("Base ERP sidecar view differs from its manifest")
    if not isinstance(view, dict):
        raise PbfmCacheError("Base ERP contract has no explicit CameraMount view")

    from .erp_camera import CameraMount
    pitch = view.get("head_pitch_down_deg", 29.0)
    if float(pitch) != 29.0:
        raise PbfmCacheError(f"PBFM cache requires the exact head-29 view, got {pitch}")
    mount = CameraMount(float(pitch))
    if mount.metadata() != view:
        raise PbfmCacheError("Base ERP view is not the exact CameraMount(29) metadata")
    if "lf_waist" in contract and not np.allclose(contract["lf_waist"], view["lf_waist"], atol=1e-12, rtol=0):
        raise PbfmCacheError("Base ERP sensor parameters differ from its camera view")
    if "rf_baseline" in contract and not np.allclose(
            contract["rf_baseline"], view["rf_baseline"], atol=1e-12, rtol=0):
        raise PbfmCacheError("Base ERP RF baseline differs from its camera view")
    return {
        "manifest": str(path),
        "manifest_sha256": digest(path),
        "contract": contract,
        "sensors": sensors,
        "calibration_identity": calibration,
        "view": copy.deepcopy(view),
        "head_pitch_down_deg": float(pitch),
    }


def _resolve_erp_manifest(cache, value=None):
    if value:
        return _resolved(value)
    manifest_path = Path(cache) / "manifest.json"
    manifest = _load_json(manifest_path)
    declared = manifest.get("erp_manifest")
    if not declared:
        raise PbfmCacheError(f"Motion cache has no ERP manifest: {manifest_path}")
    declared = Path(declared)
    return _resolved(declared if declared.is_absolute() else manifest_path.parent / declared)


def resolve_base_erp_contract(old_cache, base_erp_manifest=None, sensor_dir=None):
    """Resolve the base ERP manifest from an old motion cache unless explicit."""
    path = _resolve_erp_manifest(old_cache, base_erp_manifest)
    return load_base_erp_contract(path, sensor_dir=sensor_dir)


def select_references(index, *, limit=0, world=1, rank=0):
    """Return clean reference rows and the shared workspace without reading noise."""
    if not 0 <= rank < world or world < 1:
        raise PbfmCacheError("Invalid rank/world")
    if type(limit) is not int or limit < 0:
        raise PbfmCacheError("limit must be a nonnegative integer")
    root = _resolved(index)
    index_path = root if root.is_file() else root / "index.json"
    payload = _load_json(index_path)
    if payload.get("schema") != "md_pmg.pbfm_reference_index.v1":
        raise PbfmCacheError("Expected a PBFM v1 reference index")
    if payload.get("complete") is not True:
        raise PbfmCacheError("PBFM reference index is not complete")
    rows_path = index_path.parent / "references.jsonl"
    rows = list(_read_jsonl(rows_path))
    ids = [row.get("id") for row in rows]
    if any(not isinstance(item, str) or not item for item in ids):
        raise PbfmCacheError("Every PBFM reference needs a nonempty id")
    if len(ids) != len(set(ids)):
        raise PbfmCacheError("Duplicate PBFM reference ids")
    safe_ids = [_safe_clip_name(identifier) for identifier in ids]
    if len(safe_ids) != len(set(safe_ids)):
        raise PbfmCacheError("Reference ids collide after safe filename conversion")
    if limit:
        rows = rows[:limit]
    workspace = Path(payload["dataset"]["workspace"])
    return rows[rank::world], workspace, dict(
        index_path=index_path, index_sha256=digest(index_path),
        references_sha256=digest(rows_path), all_ids=[row["id"] for row in rows],
    )


def _reference_basename(identifier):
    return identifier.rsplit("/", 1)[-1]


def _sidecar_paths(output, suffix):
    return Path("clips") / suffix[:2] / f"{suffix}.pt"


def _safe_clip_name(identifier):
    safe = "".join(char if char.isalnum() or char in "_-." else "_" for char in identifier)
    if not safe or safe in (".", ".."):
        raise PbfmCacheError(f"Unsafe reference id: {identifier!r}")
    return safe


def _save_pair(task):
    clip_path, clip, erp_path, erp = task
    _atomic(clip_path, clip, tensor=True)
    _atomic(erp_path, erp, tensor=True)
    return clip_path, erp_path


def _load_reference_task(record, workspace):
    try:
        reference = read_reference(record["source"], workspace, verify_sha256=True)
    except PbfmDataError as error:
        raise PbfmCacheError(str(error)) from error
    from .pbfm_data import convert_reference_for_prepare
    payload = convert_reference_for_prepare(reference, export_fps=50.0)
    return record, reference, payload


def _resume_receipt(receipt_path, reference_sha, scene_sha):
    if not receipt_path.is_file():
        return None
    try:
        receipt = _load_json(receipt_path)
    except (OSError, ValueError):
        return None
    if (receipt.get("reference_sha256") != reference_sha
            or receipt.get("scene_sha256") != scene_sha):
        return None
    clip_path, erp_path = Path(receipt["clip_path"]), Path(receipt["erp_cache"])
    if not clip_path.is_file() or not erp_path.is_file():
        return None
    if digest(clip_path) != receipt["clip_sha256"] or digest(erp_path) != receipt["erp_sha256"]:
        return None
    return receipt


def _verify_erp_payload(payload, base):
    missing = sorted(set(ERP_REQUIRED_KEYS) - set(payload))
    if missing:
        raise PbfmCacheError(f"ERP sidecar lacks {', '.join(missing)}")
    if payload["schema"] != ERP_SCHEMA:
        raise PbfmCacheError("ERP sidecar schema mismatch")
    if payload["depth"].dtype != torch.float16:
        raise PbfmCacheError("ERP depth must be fp16")
    if payload["valid"].dtype != torch.bool or payload["occluded"].dtype != torch.bool:
        raise PbfmCacheError("ERP valid/occluded masks must be bool")
    if payload["frame"].dtype != torch.int64:
        raise PbfmCacheError("ERP capture frame must preserve int64 50 Hz ticks")
    if payload["view"] != base["view"]:
        raise PbfmCacheError("ERP view differs from the base head-29 contract")
    if payload["calibration_identity"] != base["calibration_identity"]:
        raise PbfmCacheError("ERP calibration differs from the base contract")
    if payload["urdf_sha256"] != base["contract"].get("urdf_sha256"):
        raise PbfmCacheError("ERP URDF differs from the base contract")
    if payload["content_sha256"] != tensor_digest(payload):
        raise PbfmCacheError("ERP content hash mismatch")


def _process_reference(item, *, output, erp_root, scene, skeleton, scanner, mount,
                       base, urdf_sha, source_identity, chunk_frames):
    record, reference, prepared = item
    q = torch.as_tensor(prepared["joint_pos"], dtype=torch.float32)
    root_position = torch.as_tensor(prepared["body_pos_w"][:, 0], dtype=torch.float32)
    root_quaternion = torch.as_tensor(prepared["body_quat_w"][:, 0], dtype=torch.float32)
    if q.ndim != 2 or q.shape[1:] != (len(JOINT_NAMES),) or len(q) != len(root_position):
        raise PbfmCacheError(f"Reference FK inputs are malformed: {record['id']}")
    if float(np.asarray(prepared["fps"]).reshape(())) != 50.0:
        raise PbfmCacheError(f"Reference is not 50 Hz: {record['id']}")

    device = scanner.device
    q = q.to(device)
    root_position = root_position.to(device)
    root_quaternion = root_quaternion.to(device)
    position50, rotation50 = skeleton.from_raw(q, root_position, root_quaternion)
    if not torch.isfinite(position50).all() or not torch.isfinite(rotation50).all():
        raise PbfmCacheError(f"Nonfinite exact FK: {record['id']}")

    dense_index = torch.arange(0, len(q), 2, device=device)
    position = position50.index_select(0, dense_index)
    rotation = rotation50.index_select(0, dense_index)
    q25 = q.index_select(0, dense_index)
    support, support_id = support_query(position[..., 28:, :], scene, chunk=4096)

    capture = torch.arange(0, len(q), 5, dtype=torch.long, device=device)
    outputs = {key: [] for key in (
        "depth", "valid", "occluded", "camera_position", "camera_rotation",
    )}
    waist = skeleton.link_names.index("waist_pitch_link")
    with torch.no_grad():
        for selected in capture.split(chunk_frames):
            camera_position, camera_rotation = mount(
                position50.index_select(0, selected)[:, waist],
                rotation50.index_select(0, selected)[:, waist],
            )
            result = scanner.scan(
                camera_position,
                camera_rotation,
                position50.index_select(0, selected),
                rotation50.index_select(0, selected),
                scene["floor"],
            )
            for key in outputs:
                outputs[key].append(result[key].cpu())
    depth = torch.cat(outputs["depth"]).half()
    valid = torch.cat(outputs["valid"])
    occluded = torch.cat(outputs["occluded"])
    camera_position = torch.cat(outputs["camera_position"])
    camera_rotation = torch.cat(outputs["camera_rotation"])
    coverage = {
        "captures": len(capture),
        "valid_pixels": int(valid.sum()),
        "valid_fraction": float(valid.float().mean()),
        "captures_with_any_valid": int(valid.flatten(1).any(-1).sum()),
        "all_invalid_captures": int((~valid.flatten(1).any(-1)).sum()),
    }

    reference_path = _resolved(reference["source_path"])
    identity = source_identity(record, scene, reference_path)
    erp = dict(
        depth=depth, valid=valid, occluded=occluded,
        frame=capture.cpu(), camera_position=camera_position,
        camera_rotation=camera_rotation, source_identity=identity,
        urdf_sha256=urdf_sha, calibration_identity=copy.deepcopy(base["calibration_identity"]),
        view=copy.deepcopy(base["view"]), schema=ERP_SCHEMA, coverage=coverage,
    )
    erp["content_sha256"] = tensor_digest(erp)
    _verify_erp_payload(erp, base)

    audit = audit_motion(
        position[:, 0].cpu().numpy(), rotation[:, 0].cpu().numpy(),
        support.cpu().numpy(), 25, motion_class=None,
    )
    motion_class = classify_motion(
        position[:, 0].cpu().numpy(), support.cpu().numpy(), 25,
        source=record["id"],
    )
    audit["decision"] = (
        "retained_for_explicit_review"
        if audit["status"] in ("exclude_backward_ascent", "exclude_backward_descent",
                               "review", "review_nonstairs")
        else "keep"
    )
    safe_id = _safe_clip_name(record["id"])
    clip_relative = _sidecar_paths(output, safe_id)
    erp_relative = _sidecar_paths(erp_root, safe_id)
    clip_path = output / clip_relative
    erp_path = erp_root / erp_relative
    clip = dict(
        support_height=support.cpu(),
        support_id=support_id.cpu(),
        scene=scene,
        observation_index=observation_indices(capture.cpu(), len(q25)).cpu(),
        erp_cache=str(erp_path.resolve()),
        position=position.cpu(),
        rotation=rotation.cpu(),
        q=q25.cpu(),
        source_sha256=record["source"]["sha256"].lower(),
        source=str(reference_path),
        id=record["id"],
    )
    erp_entry = dict(
        id=record["id"],
        cache=str(erp_path.resolve()),
        frames=len(q),
        captures=len(capture),
        split="train",
        source=str(reference_path),
        source_sha256=record["source"]["sha256"].lower(),
        source_identity=identity,
        content_sha256=erp["content_sha256"],
        view=copy.deepcopy(base["view"]),
        calibration_identity=copy.deepcopy(base["calibration_identity"]),
        coverage=coverage,
    )
    return dict(
        record=record,
        q25=q25.cpu(),
        clip=clip,
        clip_path=clip_path,
        clip_relative=clip_relative.as_posix(),
        erp=erp,
        erp_path=erp_path,
        erp_relative=erp_relative.as_posix(),
        erp_entry=erp_entry,
        audit=audit,
        motion_class=motion_class,
        reference=reference,
    )


def _motion_variant(row, clip_path, clip_sha, erp_path, erp_sha):
    return {
        "id": row["record"]["id"],
        "path": str(clip_path.resolve()),
        "cache_sha256": clip_sha,
        "erp_cache": str(erp_path.resolve()),
        "erp_cache_sha256": erp_sha,
        "source_identity": copy.deepcopy(row["erp_entry"]["source_identity"]),
        "scene_object": None,
        "scene_object_sha256": None,
        "captures": len(row["erp"]["frame"]),
        "bytes": clip_path.stat().st_size,
        "excluded_components": row["clip"]["scene"]["excluded"],
    }


def _write_receipt(output, row, clip_sha, erp_sha, audit, motion_class):
    receipt = {
        "schema": PREPARE_SCHEMA,
        "id": row["record"]["id"],
        "reference_sha256": row["record"]["source"]["sha256"].lower(),
        "scene_sha256": row["clip"]["scene"]["scene_sha256"],
        "clip_path": str(row["clip_path"].resolve()),
        "clip_sha256": clip_sha,
        "erp_cache": str(row["erp_path"].resolve()),
        "erp_sha256": erp_sha,
        "audit": audit,
        "motion_class": motion_class,
    }
    _atomic(output / "receipts" / (_safe_clip_name(row["record"]["id"]) + ".json"), receipt)
    return receipt


def _make_record(row, clip_sha, erp_sha):
    reference = row["reference"]
    clip_path = row["clip_path"].resolve()
    variant = _motion_variant(row, clip_path, clip_sha, row["erp_path"], erp_sha)
    return {
        "id": row["record"]["id"],
        "path": str(clip_path),
        "split": "train",
        "frames": len(row["q25"]),
        "source": row["reference"]["source_path"],
        "source_sha256": row["record"]["source"]["sha256"].lower(),
        "cache_sha256": clip_sha,
        "variants": [variant],
        "motion_class": row["motion_class"],
        "stair_audit": row["audit"],
        "source_lineage": copy.deepcopy(row["record"].get("lineage", {})),
        "source_field": row["record"].get("source_field", "reference"),
    }


def _prepare_contract(reference_info, base, scene, world, limit, erp_output):
    return _json_safe({
        "schema": PREPARE_SCHEMA,
        "world": world,
        "limit": limit,
        "reference_index": str(reference_info["index_path"]),
        "reference_index_sha256": reference_info["index_sha256"],
        "references_sha256": reference_info["references_sha256"],
        "erp_output": str(_resolved(erp_output)),
        "base_erp_manifest": base["manifest"],
        "base_erp_manifest_sha256": base["manifest_sha256"],
        "sensors": base["sensors"],
        "calibration_identity": base["calibration_identity"],
        "view": base["view"],
        "scene_sha256": scene["scene_sha256"],
        "scene_source": scene["source"],
        "floor_z": scene["floor"],
        "selected_ids": reference_info["all_ids"],
    })


def prepare_pbfm_cache(config):
    """Prepare one rank shard of the clean-reference motion/ERP cache."""
    from .erp_camera import CameraMount
    from .erp_scan import ERPScanner

    output = _resolved(config["output"])
    erp_root = _resolved(config["erp_output"])
    old_cache = config.get("old_cache") or config.get("merge_base")
    base = resolve_base_erp_contract(
        old_cache, config.get("base_erp_manifest"), config.get("sensor_dir")
    )
    world = int(config.get("world", 1))
    rank = int(config.get("rank", 0))
    limit = int(config.get("limit", 0))
    chunk_frames = int(config.get("chunk_frames", 256))
    if chunk_frames not in (128, 256):
        raise PbfmCacheError("chunk_frames must be 128 or 256")
    records, workspace, reference_info = select_references(
        config["reference_index"], limit=limit, world=world, rank=rank
    )
    scene = load_pbfm_scene(config["scene"], floor_height=config.get("floor_z"))
    urdf = _resolved(config["urdf"])
    urdf_sha = digest(urdf)
    if base["contract"].get("urdf_sha256") != urdf_sha:
        raise PbfmCacheError("PBFM URDF differs from the base ERP contract")
    if output == erp_root or _is_within(output, erp_root) or _is_within(erp_root, output):
        raise PbfmCacheError("Motion and ERP outputs must be independent directories")
    for source in (config["reference_index"], config["scene"]):
        if _is_within(output, source) or _is_within(erp_root, source):
            raise PbfmCacheError(f"Outputs must not be inside source inputs: {source}")
    if old_cache and (_is_within(output, old_cache) or _is_within(erp_root, old_cache)):
        raise PbfmCacheError("New preparation outputs must be independent of the old cache")
    output.mkdir(parents=True, exist_ok=True)
    erp_root.mkdir(parents=True, exist_ok=True)

    contract = _prepare_contract(reference_info, base, scene, world, limit, erp_root)
    contract_path = output / "prepare-contract.json"
    if contract_path.exists() and _load_json(contract_path) != contract:
        raise PbfmCacheError("Preparation contract changed; choose a new output directory")
    if rank == 0:
        _atomic(contract_path, contract)
    plan = {
        "schema": PREPARE_SCHEMA,
        "world": world,
        "limit": limit,
        "ids": reference_info["all_ids"],
        "contract_sha256": json_digest(contract),
    }
    plan_path = output / "prepare-plan.json"
    if plan_path.exists() and _load_json(plan_path) != plan:
        raise PbfmCacheError("Preparation plan changed; choose a new output directory")
    if rank == 0:
        _atomic(plan_path, plan)

    device = torch.device(config.get("device", "cpu"))
    if device.type == "cuda" and device.index is None:
        device = torch.device("cuda", int(os.environ.get("LOCAL_RANK", 0)))
    skeleton = Skeleton(urdf).to(device).eval()
    visuals, _ = robot_visuals(urdf, skeleton.link_names)
    scanner = ERPScanner(visuals, device=device, sensor_dir=config.get("sensor_dir"))
    scanner.set_scene(scene["triangles"])
    mount = CameraMount(base["head_pitch_down_deg"]).to(device=device, dtype=torch.float32)

    successes, failures, resumed = {}, [], 0
    writes = ThreadPoolExecutor(max_workers=2, thread_name_prefix="pbfm-write")
    prefetch = ThreadPoolExecutor(max_workers=2, thread_name_prefix="pbfm-read")
    pending_reads = deque()
    remaining_records = iter(records)
    started = time.monotonic()

    def progress(status, current=None, error=None):
        _atomic(output / f"progress-rank-{rank:05d}.json", {
            "schema": PREPARE_SCHEMA, "rank": rank, "world": world,
            "status": status, "completed": len(successes), "total": len(records),
            "resumed": resumed, "failed": len(failures), "current": current,
            "elapsed_seconds": round(time.monotonic() - started, 3), "error": error,
        })

    try:
        progress("running")
        for _ in range(min(4, len(records))):
            record = next(remaining_records)
            pending_reads.append(prefetch.submit(_load_reference_task, record, workspace))

        def next_loaded():
            future = pending_reads.popleft()
            result = future.result()
            try:
                record = next(remaining_records)
            except StopIteration:
                pass
            else:
                pending_reads.append(prefetch.submit(_load_reference_task, record, workspace))
            return result

        for number, record in enumerate(records, 1):
            progress("running", record["id"])
            safe_id = _safe_clip_name(record["id"])
            receipt_path = output / "receipts" / f"{safe_id}.json"
            resume = _resume_receipt(receipt_path, record["source"]["sha256"], scene["scene_sha256"])
            loaded = next_loaded()
            if resume is not None:
                clip_path = Path(resume["clip_path"]).resolve()
                erp_path = Path(resume["erp_cache"]).resolve()
                clip = torch.load(clip_path, map_location="cpu", weights_only=True, mmap=True)
                erp = torch.load(erp_path, map_location="cpu", weights_only=True, mmap=True)
                if (digest(clip_path) == resume["clip_sha256"]
                        and digest(erp_path) == resume["erp_sha256"]
                        and tensor_digest(erp) == erp["content_sha256"]):
                    row = dict(
                        record=record,
                        q25=clip["q"],
                        clip=clip,
                        clip_path=clip_path,
                        erp=erp,
                        erp_path=erp_path,
                        audit=resume["audit"],
                        motion_class=resume["motion_class"],
                        reference=loaded[1],
                        erp_entry=dict(
                            id=record["id"], cache=str(erp_path),
                            frames=int(erp["frame"][-1] + 1),
                            captures=len(erp["frame"]), split="train",
                            source=loaded[1]["source_path"],
                            source_sha256=record["source"]["sha256"].lower(),
                            source_identity=erp["source_identity"],
                            content_sha256=erp["content_sha256"],
                            view=erp["view"],
                            calibration_identity=erp["calibration_identity"],
                        ),
                    )
                    successes[record["id"]] = _make_record(
                        row, resume["clip_sha256"], resume["erp_sha256"]
                    )
                    resumed += 1
                    continue

            try:
                row = _process_reference(
                    loaded, output=output, erp_root=erp_root, scene=scene,
                    skeleton=skeleton, scanner=scanner, mount=mount, base=base,
                    urdf_sha=urdf_sha,
                    source_identity=lambda rec, sc, ref: reference_source_identity(rec, sc, ref),
                    chunk_frames=chunk_frames,
                )
                saved = writes.submit(_save_pair, (
                    row["clip_path"], row["clip"], row["erp_path"], row["erp"],
                ))
                saved.result()
                clip_sha, erp_sha = digest(row["clip_path"]), digest(row["erp_path"])
                _write_receipt(
                    output, row, clip_sha, erp_sha, row["audit"], row["motion_class"]
                )
                successes[record["id"]] = _make_record(row, clip_sha, erp_sha)
            except Exception as error:
                failures.append({
                    "id": record["id"], "source": record["source"]["path"],
                    "reason": f"{type(error).__name__}: {error}",
                })
                progress("running", record["id"], str(error))
            if number % 25 == 0 or number == len(records) or failures:
                print(
                    f"PBFM rank {rank}/{world}: {number}/{len(records)} "
                    f"complete={len(successes)} resumed={resumed} failed={len(failures)}",
                    flush=True,
                )
        _atomic(output / f"shard-{rank:05d}-of-{world:05d}.json", {
            "schema": PREPARE_SCHEMA,
            "contract_sha256": json_digest(contract),
            "rank": rank,
            "world": world,
            "records": successes,
            "failures": failures,
        })
        progress("failed" if failures else "complete", error=failures[0]["reason"] if failures else None)
        if failures:
            raise PbfmCacheError(f"{len(failures)} references failed; first: {failures[0]}")
    finally:
        prefetch.shutdown(wait=True, cancel_futures=True)
        writes.shutdown(wait=True, cancel_futures=True)
    return output / f"shard-{rank:05d}-of-{world:05d}.json"


def _read_shards(cache, world):
    path = Path(cache)
    plan = _load_json(path / "prepare-plan.json")
    if int(plan["world"]) != int(world):
        raise PbfmCacheError("Finalize world size differs from the preparation plan")
    records = {}
    for rank in range(world):
        shard_path = path / f"shard-{rank:05d}-of-{world:05d}.json"
        if not shard_path.is_file():
            raise FileNotFoundError(f"Missing completed shard: {shard_path}")
        shard = _load_json(shard_path)
        if shard.get("contract_sha256") != plan["contract_sha256"]:
            raise PbfmCacheError(f"Shard contract mismatch: {shard_path}")
        if shard.get("failures"):
            raise PbfmCacheError(f"Shard contains failed references: {shard_path}")
        for identifier, row in shard["records"].items():
            if identifier in records:
                raise PbfmCacheError(f"Duplicate clip id across shards: {identifier}")
            records[identifier] = row
    expected = set(plan["ids"])
    if set(records) != expected:
        missing = sorted(expected - set(records))
        extra = sorted(set(records) - expected)
        raise PbfmCacheError(
            f"Shard coverage mismatch; missing={missing[:8]} extra={extra[:8]}"
        )
    return plan, [records[identifier] for identifier in plan["ids"]]


def _check_concrete_files(records, cache):
    cache = Path(cache)
    for row in records:
        clip = Path(row["path"])
        if not clip.is_file():
            raise FileNotFoundError(f"Missing clip payload: {clip}")
        receipt = cache / "receipts" / (_safe_clip_name(row["id"]) + ".json")
        if not receipt.is_file():
            raise FileNotFoundError(f"Missing per-clip receipt: {receipt}")
        variants = row.get("variants", [row])
        if not variants:
            raise PbfmCacheError(f"Clip has no variants: {row['id']}")
        for variant in variants:
            path = Path(variant["path"])
            if not path.is_file():
                raise FileNotFoundError(f"Missing variant payload: {path}")
            erp = Path(variant.get("erp_cache", ""))
            if not erp.is_file():
                raise FileNotFoundError(f"Missing ERP sidecar: {erp}")


def _erp_record_absolute(record, erp_root):
    keep = (
        "id", "cache", "frames", "captures", "split", "source", "family",
        "source_sha256", "record_identity", "cache_sha256", "content_sha256",
        "source_identity", "view", "calibration_identity", "coverage",
    )
    result = {key: copy.deepcopy(record[key]) for key in keep if key in record}
    if "cache" not in result:
        raise PbfmCacheError(f"Base ERP record has no cache path: {record.get('id')}")
    cache = Path(result["cache"])
    result["cache"] = str((cache if cache.is_absolute() else erp_root / cache).resolve())
    if "variants" in record:
        variants = []
        for entry in record["variants"]:
            item = {key: copy.deepcopy(entry[key]) for key in keep if key in entry}
            cache = Path(item["cache"])
            item["cache"] = str((cache if cache.is_absolute() else erp_root / cache).resolve())
            if "erp_cache" in item:
                erp_cache = Path(item["erp_cache"])
                item["erp_cache"] = str(
                    (erp_cache if erp_cache.is_absolute() else erp_root / erp_cache).resolve()
                )
            variants.append(item)
        result["variants"] = variants
    return result


def _motion_record_absolute(row, motion_root, erp_root, erp_records):
    result = copy.deepcopy(row)
    path = Path(result["path"])
    result["path"] = str((path if path.is_absolute() else motion_root / path).resolve())
    variants = []
    for entry in result.get("variants", [result]):
        item = copy.deepcopy(entry)
        path = Path(item["path"])
        item["path"] = str((path if path.is_absolute() else motion_root / path).resolve())
        erp_record = erp_records.get(item.get("id"))
        declared = item.get("erp_cache")
        if declared:
            path = Path(declared)
            item["erp_cache"] = str((path if path.is_absolute() else erp_root / path).resolve())
        elif erp_record is not None:
            item["erp_cache"] = str(Path(erp_record["cache"]).resolve())
        if erp_record is not None and "cache_sha256" in erp_record:
            item["erp_cache_sha256"] = erp_record["cache_sha256"]
        variants.append(item)
    result["variants"] = variants
    return result


def _erp_lookup(records):
    lookup = {}
    for row in records:
        for entry in (row, *row.get("variants", [])):
            identifier = entry.get("id")
            if identifier in lookup:
                previous = lookup[identifier]
                if (Path(previous.get("cache", "")).resolve()
                        != Path(entry.get("cache", "")).resolve()):
                    raise PbfmCacheError(f"Duplicate ERP record id: {identifier}")
                continue
            lookup[identifier] = entry
    return lookup


def _verify_sidecar_views(paths, expected_view, expected_calibration):
    unique = sorted({str(Path(path).resolve()) for path in paths})

    def check(path):
        payload = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        if payload.get("view") != expected_view:
            raise PbfmCacheError(f"ERP view differs across merged caches: {path}")
        if payload.get("calibration_identity") != expected_calibration:
            raise PbfmCacheError(f"ERP calibration differs across merged caches: {path}")
        return path

    with ThreadPoolExecutor(max_workers=8) as pool:
        for _ in pool.map(check, unique, chunksize=8):
            pass


def attach_noise_cache(records, noise_manifest):
    """Attach parent-grouped noise records without adding motion/clip rows."""
    manifest = _resolved(noise_manifest)
    data = _load_json(manifest)
    rows = data.get("records", [])
    grouped = {}
    for row in rows:
        identifier = str(row.get("id", ""))
        parent = row.get("parent_id") or identifier
        if not parent:
            raise PbfmCacheError(f"Noise record has no parent grouping: {identifier!r}")
        path = Path(row.get("path", ""))
        if not path.is_absolute():
            path = manifest.parent / path
        if not path.is_file():
            raise FileNotFoundError(f"Missing noise payload: {path}")
        if parent in grouped:
            raise PbfmCacheError(f"Duplicate parent noise cache: {parent}")
        grouped[parent] = str(path.resolve())
    for row in records:
        linked = grouped.get(row["id"])
        if linked:
            row["noise_cache"] = linked
    return {
        "manifest": str(manifest),
        "manifest_sha256": digest(manifest),
        "records": len(rows),
        "parents": len(grouped),
    }


def finalize_pbfm_cache(config):
    """Merge new reference rows with the old cache without rebuilding payloads."""
    cache = _resolved(config["output"])
    old_cache = _resolved(config.get("merge_base") or config["old_cache"])
    final_output = _resolved(config.get("final_output") or config["finalize_output"])
    for source in (cache, old_cache):
        if final_output == source or final_output.is_relative_to(source):
            raise PbfmCacheError("Final output must be a separate directory")
    existing = final_output / "manifest.json"
    if final_output.exists() and not existing.is_file() and not (final_output / "erp/manifest.json").is_file():
        raise PbfmCacheError("Existing final output is not a completed or interrupted PBFM merge")
    if existing.is_file():
        if config.get("noise_cache"):
            manifest = _load_json(existing)
            manifest["noise_manifest"] = attach_noise_cache(
                manifest["records"], config["noise_cache"]
            )
            _atomic(existing, manifest)
        return existing

    plan = _load_json(cache / "prepare-plan.json")
    _, new_records = _read_shards(cache, int(plan["world"]))
    _check_concrete_files(new_records, cache)
    ids = [row["id"] for row in new_records]
    if len(ids) != len(set(ids)):
        raise PbfmCacheError("Duplicate new reference ids")

    contract_path = cache / "prepare-contract.json"
    contract = _load_json(contract_path)
    base = load_base_erp_contract(
        contract["base_erp_manifest"], sensor_dir=config.get("sensor_dir")
    )
    if base["manifest_sha256"] != contract["base_erp_manifest_sha256"]:
        raise PbfmCacheError("Base ERP manifest changed after preparation")
    if base["view"] != contract["view"] or base["calibration_identity"] != contract["calibration_identity"]:
        raise PbfmCacheError("Base ERP view/calibration changed after preparation")

    old_manifest_path = old_cache / "manifest.json"
    old_manifest = _load_json(old_manifest_path)
    old_erp_path = _resolve_erp_manifest(old_cache, config.get("base_erp_manifest"))
    old_erp = _load_json(old_erp_path)
    old_erp_root = old_erp_path.parent
    old_erp_records = [_erp_record_absolute(row, old_erp_root) for row in old_erp["records"]]
    old_excluded = copy.deepcopy(old_erp.get("excluded", []))
    old_filtered = copy.deepcopy(old_erp.get("filtered", []))
    old_erp_lookup = _erp_lookup(old_erp_records)
    old_records = [
        _motion_record_absolute(row, old_cache, old_erp_root, old_erp_lookup)
        for row in old_manifest["records"]
    ]
    old_ids = [row["id"] for row in old_records]
    selected_old_ids = set(old_ids)
    old_erp_records = [row for row in old_erp_records if row["id"] in selected_old_ids]
    if len(old_ids) != len(set(old_ids)):
        raise PbfmCacheError("Duplicate ids in old motion cache")
    collision = sorted(set(ids) & set(old_ids))
    if collision:
        raise PbfmCacheError(f"New/old clip id collision: {collision[:8]}")

    new_erp_records = []
    new_erp_lookup = {}
    for motion in new_records:
        variant = motion["variants"][0]
        erp = torch.load(variant["erp_cache"], map_location="cpu", weights_only=True, mmap=True)
        record = dict(
            id=motion["id"],
            cache=variant["erp_cache"],
            frames=int(motion["frames"] * 2),
            captures=len(erp["frame"]),
            split="train",
            source=motion["source"],
            source_sha256=motion["source_sha256"],
            source_identity=erp["source_identity"],
            content_sha256=erp["content_sha256"],
            cache_sha256=digest(variant["erp_cache"]),
            view=erp["view"],
            calibration_identity=erp["calibration_identity"],
            coverage=erp.get("coverage"),
        )
        new_erp_records.append(record)
        new_erp_lookup[record["id"]] = record

    new_erp_root = Path(contract.get(
        "erp_output", Path(new_records[0]["variants"][0]["erp_cache"]).parents[2]
    ))
    new_erp_contract = {
        "schema": ERP_SCHEMA,
        "fps": 50,
        "capture_stride": 5,
        "depth_max": 8.0,
        "depth_metric": "optical_z_m",
        "urdf_sha256": base["contract"]["urdf_sha256"],
        "sensors": copy.deepcopy(base["sensors"]),
        "view": copy.deepcopy(base["view"]),
        "calibration_identity": copy.deepcopy(base["calibration_identity"]),
        "lf_waist": copy.deepcopy(base["contract"].get("lf_waist", base["view"]["lf_waist"])),
        "rf_baseline": copy.deepcopy(base["contract"].get("rf_baseline", base["view"]["rf_baseline"])),
        "self_occlusion": bool(base["contract"].get("self_occlusion", True)),
        "floor_z": contract.get("floor_z", 0.0),
        "source_identity": {
            "kind": "pbfm_terrain_json",
            "scene_sha256": contract["scene_sha256"],
            "scene_source": contract["scene_source"],
        },
    }
    new_erp_manifest_path = new_erp_root / "manifest.json"
    _atomic(new_erp_manifest_path, {
        "schema": ERP_SCHEMA,
        "contract": new_erp_contract,
        "records": new_erp_records,
        "coverage": {
            "requested": len(new_erp_records),
            "complete": len(new_erp_records),
            "excluded": 0,
            "completed_by_source": {"pbfm_reference": len(new_erp_records)},
        },
        "excluded": [],
        "filtered": [],
    })

    combined_erp_records = old_erp_records + new_erp_records
    _erp_lookup(combined_erp_records)
    sidecar_paths = []
    for motion in new_records + old_records:
        for variant in motion.get("variants", [motion]):
            sidecar_paths.append(variant["erp_cache"])
    if config.get("verify_views", True):
        _verify_sidecar_views(sidecar_paths, base["view"], base["calibration_identity"])

    new_manifest = {
        "schema": MOTION_SCHEMA,
        "coordinate_frame": "z_up",
        "fps": 25,
        "urdf": str(_resolved(config["urdf"])),
        "urdf_sha256": base["contract"]["urdf_sha256"],
        "joint_names": list(JOINT_NAMES),
        "nodes": list(Skeleton(config["urdf"]).link_names),
        "records": new_records,
        "erp_manifest": str(new_erp_manifest_path.resolve()),
        "erp_manifest_sha256": digest(new_erp_manifest_path),
        "erp_view": copy.deepcopy(base["view"]),
        "source_groups": {
            "pbfm_reference": {
                "kind": "original_reference_only",
                "split": "train",
                "clips": len(new_records),
                "ids_sha256": json_digest(ids),
                "reference_index": contract["reference_index"],
                "reference_index_sha256": contract["reference_index_sha256"],
                "scene_sha256": contract["scene_sha256"],
            },
        },
    }
    _atomic(cache / "manifest.json", new_manifest)

    combined_records = new_records + old_records
    combined_ids = [row["id"] for row in combined_records]
    if len(combined_ids) != len(set(combined_ids)):
        raise PbfmCacheError("Combined motion ids are not unique")
    noise_info = None
    if config.get("noise_cache"):
        noise_info = attach_noise_cache(combined_records, config["noise_cache"])
    combined_erp_contract = {
        "schema": ERP_SCHEMA,
        "fps": 50,
        "capture_stride": 5,
        "depth_max": 8.0,
        "depth_metric": "optical_z_m",
        "urdf_sha256": base["contract"]["urdf_sha256"],
        "sensors": copy.deepcopy(base["sensors"]),
        "view": copy.deepcopy(base["view"]),
        "calibration_identity": copy.deepcopy(base["calibration_identity"]),
        "lf_waist": copy.deepcopy(base["contract"].get("lf_waist", base["view"]["lf_waist"])),
        "rf_baseline": copy.deepcopy(base["contract"].get("rf_baseline", base["view"]["rf_baseline"])),
        "self_occlusion": bool(base["contract"].get("self_occlusion", True)),
        "floor_z": contract.get("floor_z", 0.0),
        "sources": {
            "pbfm_reference": {
                "kind": "pbfm_terrain_json",
                "scene_sha256": contract["scene_sha256"],
                "scene_source": contract["scene_source"],
                "records": len(new_erp_records),
            },
            "legacy": {
                "manifest": str(old_erp_path),
                "manifest_sha256": digest(old_erp_path),
                "records": len(old_erp_records),
            },
        },
    }
    combined_erp = {
        "schema": ERP_SCHEMA,
        "contract": combined_erp_contract,
        "records": combined_erp_records,
        "coverage": {
            "requested": len(combined_erp_records) + len(old_excluded),
            "complete": len(combined_erp_records),
            "excluded": len(old_excluded),
            "filtered": len(old_filtered),
            "completed_by_source": dict(Counter(
                "pbfm_reference" if row["id"] in new_erp_lookup else "legacy"
                for row in combined_erp_records
            )),
        },
        "excluded": old_excluded,
        "filtered": old_filtered,
    }
    final_output.mkdir(parents=True, exist_ok=True)
    erp_manifest_path = final_output / "erp" / "manifest.json"
    _atomic(erp_manifest_path, combined_erp)

    combined_manifest = {
        "schema": MOTION_SCHEMA,
        "coordinate_frame": "z_up",
        "fps": 25,
        "urdf": new_manifest["urdf"],
        "urdf_sha256": new_manifest["urdf_sha256"],
        "joint_names": new_manifest["joint_names"],
        "nodes": new_manifest["nodes"],
        "converter_sha256": {
            "pbfm_cache.py": digest(Path(__file__)),
        },
        "motion_manifest": str((cache / "manifest.json").resolve()),
        "motion_manifest_sha256": digest(cache / "manifest.json"),
        "motion_manifest_scope": "all_selected_original_reference_inputs",
        "erp_manifest": str(erp_manifest_path.resolve()),
        "erp_manifest_sha256": digest(erp_manifest_path),
        "erp_view": copy.deepcopy(base["view"]),
        "records": combined_records,
        "source_groups": {
            **new_manifest["source_groups"],
            "legacy_clean_forward_stairs": {
                "kind": "existing_clean_cache",
                "clips": len(old_records),
                "path": str(old_cache),
                "manifest_sha256": digest(old_manifest_path),
            },
        },
        "counts": {
            "total": len(combined_records),
            "pbfm_reference": len(new_records),
            "legacy": len(old_records),
            "train": sum(row.get("split") == "train" for row in combined_records),
            "validation": sum(row.get("split") == "validation" for row in combined_records),
        },
        "noise_manifest": noise_info,
    }
    # This is an input roster, not a second copy of the motion payloads.
    old_motion_path = Path(old_manifest["motion_manifest"])
    old_motion = _load_json(old_motion_path)
    old_motion_rows = {row["id"]: row for split in ("train", "validation")
                       for row in old_motion[split]}
    exported = _load_json(Path(contract["reference_index"]).parent / "manifest.json")
    reference_frames = {row["id"]: row["frames"] for row in exported["train"]}
    source_roster = dict(train=[], validation=[], body_names=old_motion["body_names"],
                         joint_names=list(JOINT_NAMES), fps=50)
    for row in combined_records:
        if row["id"] in new_erp_lookup:
            source = dict(id=row["id"], path=row["source"], cache=row["source"],
                          frames=reference_frames[row["id"]], fps=50,
                          source_format="pbfm_reference_npz", source_field="reference")
        else:
            source = copy.deepcopy(old_motion_rows[row["id"]])
            source["cache"] = str((old_motion_path.parent / source["cache"]).resolve())
        source_roster[row["split"]].append(source)
    source_path = final_output / "motion-manifest.json"
    _atomic(source_path, source_roster)
    combined_manifest.update(motion_manifest=str(source_path.resolve()),
                             motion_manifest_sha256=digest(source_path))
    motion_manifest_path = final_output / "manifest.json"
    _atomic(motion_manifest_path, combined_manifest)
    return motion_manifest_path


def verify_final_cache(manifest_path, *, verify_views=True):
    """Validate concrete files and the combined ERP contract."""
    path = _resolved(manifest_path)
    manifest = _load_json(path)
    root = path.parent
    records = manifest["records"]
    ids = [row["id"] for row in records]
    if len(ids) != len(set(ids)):
        raise PbfmCacheError("Final manifest has duplicate clip ids")
    erp_path = Path(manifest["erp_manifest"])
    if digest(erp_path) != manifest["erp_manifest_sha256"]:
        raise PbfmCacheError("Final ERP manifest hash mismatch")
    sidecars = []
    for row in records:
        row_path = Path(row["path"])
        if not row_path.is_file():
            raise FileNotFoundError(f"Missing final clip: {row_path}")
        for variant in row.get("variants", [row]):
            item = Path(variant["path"])
            erp = Path(variant["erp_cache"])
            if not item.is_file() or not erp.is_file():
                raise FileNotFoundError(f"Missing final variant/ERP: {row['id']}")
            sidecars.append(erp)
    if verify_views:
        _verify_sidecar_views(
            sidecars, manifest["erp_view"], _load_json(erp_path)["contract"]["calibration_identity"]
        )
    return {
        "manifest": str(path),
        "clips": len(records),
        "pbfm_reference": int(manifest["counts"]["pbfm_reference"]),
        "legacy": int(manifest["counts"]["legacy"]),
        "erp_manifest": str(erp_path),
    }


prepare_cache = prepare_pbfm_cache
finalize_cache = finalize_pbfm_cache
merge_cache = finalize_pbfm_cache
convert_terrain = load_pbfm_scene
