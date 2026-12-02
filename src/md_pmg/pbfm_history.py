"""Compact PBFM noise histories aligned to the original reference clock."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
import re
import tempfile
from typing import Iterable, Mapping, Sequence

import numpy as np
import torch

from .pbfm_data import (
    FULL_STATE_MODES,
    TARGET_ONLY_MODE,
    load_noise_input,
    read_reference,
    sha256_file,
)
from .skeleton import JOINT_NAMES


NOISE_SCHEMA = "md_pmg.noise_history.v1"
CACHE_SCHEMA = "md_pmg.noise_history_cache.v1"
_SAFE_ID = re.compile(r"^[A-Za-z0-9_.-]+$")


def _jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()]


def _slerp_xyzw(first: np.ndarray, second: np.ndarray,
                fraction: np.ndarray) -> np.ndarray:
    """Shortest-arc SLERP for arrays ending in xyzw."""
    first = first / np.maximum(np.linalg.norm(first, axis=-1, keepdims=True), 1e-12)
    second = second / np.maximum(np.linalg.norm(second, axis=-1, keepdims=True), 1e-12)
    dot = np.sum(first*second, axis=-1, keepdims=True)
    second = np.where(dot < 0., -second, second)
    dot = np.clip(np.abs(dot), 0., 1.)
    theta = np.arccos(dot)
    sine = np.sin(theta)
    weight = fraction[..., None]
    spherical_first = np.sin((1.-weight)*theta)/np.maximum(sine, 1e-7)
    spherical_second = np.sin(weight*theta)/np.maximum(sine, 1e-7)
    result = spherical_first*first+spherical_second*second
    linear = first+(second-first)*weight
    result = np.where(sine > 1e-7, result, linear)
    return result/np.maximum(np.linalg.norm(result, axis=-1, keepdims=True), 1e-12)


def _aligned_mapping(mapping: np.ndarray, valid: np.ndarray,
                     target_time: np.ndarray, tolerance: float = 1e-7):
    """Invert one explicit noise->reference map without crossing invalid gaps."""
    mapping = np.asarray(mapping, dtype=np.float64).reshape(-1)
    valid = np.asarray(valid, dtype=bool).reshape(-1)
    target_time = np.asarray(target_time, dtype=np.float64)
    if mapping.shape != valid.shape or mapping.ndim != 1 or not len(mapping):
        raise ValueError("noise time map and validity mask must be non-empty vectors")
    if not np.isfinite(mapping).all() or not np.isfinite(target_time).all():
        raise ValueError("noise time map and reference time must be finite")
    # Every maximal valid run is one usable clock interval. Do not sort: a
    # non-monotonic run is a contract violation, not something to repair.
    starts = np.flatnonzero(valid & np.r_[True, ~valid[:-1]])
    ends = np.flatnonzero(valid & np.r_[~valid[1:], True])
    for start, end in zip(starts, ends):
        if end > start and np.any(np.diff(mapping[start:end+1]) < -tolerance):
            raise ValueError("noise time map is not monotonic inside a valid interval")

    lower = np.zeros(len(target_time), dtype=np.int64)
    upper = np.zeros(len(target_time), dtype=np.int64)
    fraction = np.zeros(len(target_time), dtype=np.float64)
    usable = np.zeros(len(target_time), dtype=bool)
    # Search each valid run independently. This is vectorized over reference
    # frames and only loops over the (small) number of invalid-delimited runs.
    for start, end in zip(starts, ends):
        run = mapping[start:end+1]
        run_lower = np.searchsorted(run, target_time, side="right")-1
        inside = run_lower >= 0
        exact = np.zeros(len(target_time), dtype=bool)
        exact[inside] = np.abs(
            run[run_lower[inside]]-target_time[inside]
        ) <= tolerance
        index = np.clip(run_lower, 0, len(run)-1)
        next_index = np.minimum(index+1, len(run)-1)
        span = run[next_index]-run[index]
        interpolate = (
            ~exact & (index < len(run)-1) & (span > tolerance)
            & (target_time >= run[index]-tolerance)
            & (target_time <= run[next_index]+tolerance)
        )
        take = (exact | interpolate) & ~usable
        run_fraction = np.divide(
            target_time-run[index], span,
            out=np.zeros_like(target_time), where=span > tolerance,
        )
        run_fraction = np.clip(run_fraction, 0., 1.)
        run_fraction[exact] = 0.
        lower[take] = start+index[take]
        upper[take] = start+next_index[take]
        fraction[take] = run_fraction[take]
        usable[take] = True
    return lower, upper, fraction, usable


def align_noise(
    reference: Mapping,
    noise: Mapping,
    *,
    frame_stride: int = 2,
) -> dict[str, np.ndarray]:
    """Align one full-state noise trajectory to reference ``time_sec[::2]``.

    Invalid target intervals remain invalid. No endpoint or gap values are
    fabricated, and the mapping is never replaced by an identity map.
    """
    reference_time = np.asarray(reference["time_sec"], dtype=np.float64)
    if len(reference_time) == 0 or np.any(np.diff(reference_time) <= 0):
        raise ValueError("reference time_sec must be non-empty and strictly increasing")
    target_time = reference_time[::int(frame_stride)]
    noise_time = np.asarray(noise["time_sec"], dtype=np.float64).reshape(-1)
    if len(noise_time) == 0 or np.any(np.diff(noise_time) <= 0):
        raise ValueError("noise time_sec must be non-empty and strictly increasing")
    lower, upper, fraction, valid = _aligned_mapping(
        noise["noise_to_parent_actual_time"], noise["noise_valid_mask"], target_time
    )
    joint = np.asarray(noise["joint_pos_rad"], dtype=np.float64)
    root_position = np.asarray(noise["root_pos_w"], dtype=np.float64)
    root_quat_xyzw = np.asarray(noise["root_quat_xyzw"], dtype=np.float64)
    expected = (len(noise_time),)
    if (joint.shape != (*expected, len(JOINT_NAMES))
            or root_position.shape != (*expected, 3)
            or root_quat_xyzw.shape != (*expected, 4)):
        raise ValueError("full-state noise arrays do not match noise time")
    if not (np.isfinite(joint).all() and np.isfinite(root_position).all()
            and np.isfinite(root_quat_xyzw).all()):
        raise ValueError("full-state noise contains non-finite values")
    if np.any(np.linalg.norm(root_quat_xyzw, axis=-1) < 1e-8):
        raise ValueError("full-state noise contains a zero root quaternion")

    weight = fraction[:, None]
    q = np.zeros((len(target_time), len(JOINT_NAMES)), dtype=np.float32)
    position = np.zeros((len(target_time), 3), dtype=np.float32)
    quaternion_wxyz = np.zeros((len(target_time), 4), dtype=np.float32)
    quaternion_xyzw = _slerp_xyzw(
        root_quat_xyzw[lower], root_quat_xyzw[upper], fraction
    )
    q[valid] = (
        joint[lower[valid]]*(1.-weight[valid])
        + joint[upper[valid]]*weight[valid]
    ).astype(np.float32)
    position[valid] = (
        root_position[lower[valid]]*(1.-weight[valid])
        + root_position[upper[valid]]*weight[valid]
    ).astype(np.float32)
    quaternion_wxyz[valid] = quaternion_xyzw[valid][:, (3, 0, 1, 2)].astype(np.float32)
    return dict(
        q=q,
        root_position=position,
        root_quaternion=quaternion_wxyz,
        valid=valid,
        target_time=target_time.astype(np.float64),
    )


def _atomic_torch_save(payload, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    temporary = Path(name)
    try:
        with os.fdopen(fd, "wb") as stream:
            torch.save(payload, stream)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
        directory = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
    finally:
        temporary.unlink(missing_ok=True)


def _prepare_parent(task) -> dict:
    reference_row, noise_rows, workspace, output = task
    reference = read_reference(reference_row["source"], workspace)
    if not np.isclose(float(reference["source_fps"]), 50.):
        raise ValueError(
            f"PBFM noise alignment requires the original 50Hz reference: "
            f"{reference_row['id']}"
        )
    variants = []
    for row in noise_rows:
        noise = load_noise_input(row, workspace)
        aligned = align_noise(reference, noise)
        variants.append(dict(
            variant_id=row["variant_id"],
            source=row["source"],
            source_descriptor=noise["source_descriptor"],
            source_sha256=row["source"]["sha256"],
            data_fingerprint_sha256=row.get(
                "lineage_fingerprints", {}
            ).get("data_fingerprint_sha256"),
            q=aligned["q"],
            root_position=aligned["root_position"],
            root_quaternion=aligned["root_quaternion"],
            valid=aligned["valid"],
        ))
    frames = len(reference["time_sec"][::2])
    payload = dict(
        schema=NOISE_SCHEMA,
        parent_id=reference_row["parent_id"],
        variant_ids=[row["variant_id"] for row in variants],
        q=torch.from_numpy(np.stack([row["q"] for row in variants])),
        root_position=torch.from_numpy(np.stack([row["root_position"] for row in variants])),
        root_quaternion=torch.from_numpy(np.stack([row["root_quaternion"] for row in variants])),
        valid=torch.from_numpy(np.stack([row["valid"] for row in variants])),
        sources=[dict(
            variant_id=row["variant_id"],
            descriptor=row["source_descriptor"],
            sha256=row["source_sha256"],
            data_fingerprint_sha256=row["data_fingerprint_sha256"],
        ) for row in variants],
        reference=dict(
            id=reference_row["id"],
            descriptor=reference_row["source"],
            descriptor_sha256=reference_row["source"]["sha256"],
            source_path=reference["source_path"],
            source_fps=float(reference["source_fps"]),
            frame_stride=2,
            aligned_fps=25.,
            frame_count=frames,
        ),
    )
    filename = Path("clips")/reference_row["id"][:2]/f"{reference_row['id']}.pt"
    path = Path(output)/filename
    _atomic_torch_save(payload, path)
    return dict(
        id=reference_row["id"],
        parent_id=reference_row["parent_id"],
        path=filename.as_posix(),
        variants=[row["variant_id"] for row in variants],
        variant_ids=[row["variant_id"] for row in variants],
        frames=frames,
        bytes=path.stat().st_size,
        cache_sha256=sha256_file(path),
        source_noise_sha256=[row["source_sha256"] for row in variants],
        valid_frames=[int(row["valid"].sum()) for row in variants],
    )


def _selected(row: Mapping, selected_ids: Sequence[str] | None) -> bool:
    if selected_ids is None:
        return True
    choices = set(selected_ids)
    return (row["id"] in choices or row.get("parent_id") in choices
            or row.get("variant_id") in choices)


def prepare_noise_cache(
    index_dir: str | Path,
    output: str | Path,
    workers: int = 16,
    selected_ids: Iterable[str] | None = None,
) -> dict:
    """Build one compact aligned torch file per parent with full-state noise."""
    if workers < 1:
        raise ValueError("workers must be at least 1")
    index_dir, output = Path(index_dir), Path(output)
    index_path = index_dir/"index.json"
    index = json.loads(index_path.read_text(encoding="utf-8"))
    workspace = Path(index["dataset"]["workspace"])
    reference_rows = _jsonl(index_dir/"references.jsonl")
    noise_rows = _jsonl(index_dir/"noise.jsonl")
    selected = None if selected_ids is None else sorted(set(map(str, selected_ids)))
    references = {row["id"]: row for row in reference_rows}
    grouped: dict[str, list[dict]] = {}
    excluded = []
    for row in noise_rows:
        if row.get("condition_only") or row.get("representation_mode") == TARGET_ONLY_MODE:
            excluded.append(dict(id=row["id"], parent_id=row["parent_id"],
                                 variant_id=row["variant_id"],
                                 reason="target_only_has_no_joint_root_history"))
            continue
        if not _selected(row, selected):
            continue
        if row.get("representation_mode") not in FULL_STATE_MODES:
            excluded.append(dict(id=row["id"], parent_id=row["parent_id"],
                                 variant_id=row["variant_id"],
                                 reason="unsupported_representation_mode"))
            continue
        parent_id = row.get("parent_id")
        if parent_id not in references:
            raise ValueError(f"noise parent has no reference: {parent_id}")
        if not _SAFE_ID.fullmatch(parent_id):
            raise ValueError(f"unsafe parent id for noise cache filename: {parent_id}")
        grouped.setdefault(parent_id, []).append(row)
    if not grouped:
        raise ValueError("noise index contains no selected full-state records")

    selected_parents = [row["id"] for row in reference_rows if row["id"] in grouped]
    tasks = [
        (references[parent_id], grouped[parent_id], str(workspace), str(output))
        for parent_id in selected_parents
    ]
    output.mkdir(parents=True, exist_ok=False)
    if workers == 1:
        records = [_prepare_parent(task) for task in tasks]
    else:
        with ProcessPoolExecutor(
            max_workers=workers, mp_context=multiprocessing.get_context("spawn")
        ) as pool:
            records = list(pool.map(_prepare_parent, tasks, chunksize=1))
    manifest = dict(
        schema=CACHE_SCHEMA,
        payload_schema=NOISE_SCHEMA,
        source_index=str(index_path.resolve()),
        source_index_sha256=sha256_file(index_path),
        source_digest_sha256=index.get("integrity", {}).get("noise_digest_sha256"),
        workspace=str(workspace.resolve()),
        frame_stride=2,
        fps=25.,
        quaternion_order="wxyz",
        joint_names=list(JOINT_NAMES),
        records=records,
        excluded=excluded,
        excluded_target_only=[
            row for row in excluded
            if row["reason"].startswith("target_only")
        ],
        counts=dict(
            parents=len(records),
            variants=sum(len(row["variants"]) for row in records),
            frames=sum(row["frames"]*len(row["variants"]) for row in records),
            excluded_target_only=sum(
                row["reason"].startswith("target_only") for row in excluded
            ),
        ),
    )
    (output/"manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True)+"\n", encoding="utf-8"
    )
    return manifest


class PBFMHistoryBank:
    """Device-resident aligned noisy histories for the corpus's local records."""

    def __init__(self, corpus, skeleton=None):
        self.device = torch.device(corpus.device)
        self.records = list(corpus.records)
        self.corpus_root = Path(corpus.root)
        counts, offsets, frame_offsets, variant_frames = [], [], [], []
        q, position, quaternion, valid = [], [], [], []
        variant_ids, source_digests, paths = [], [], []
        total_variants = 0
        total_frames = 0
        manifest_hashes = set()
        for row in self.records:
            relative = row.get("noise_cache")
            if relative is None:
                counts.append(0)
                offsets.append(total_variants)
                variant_ids.append([])
                source_digests.append([])
                paths.append(None)
                continue
            path = Path(relative)
            if not path.is_absolute():
                path = self.corpus_root/path
            payload = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
            if payload.get("schema") != NOISE_SCHEMA:
                raise ValueError(f"Unsupported noise cache schema in {path}")
            if payload.get("parent_id") != row["id"]:
                raise ValueError(f"Noise cache parent differs from corpus row: {path}")
            expected = (len(payload["variant_ids"]), row["frames"])
            tensors = {key: payload[key] for key in
                       ("q", "root_position", "root_quaternion", "valid")}
            if (tensors["q"].shape[:2] != expected or tensors["q"].shape[2:] != (27,)
                    or tensors["root_position"].shape != (*expected, 3)
                    or tensors["root_quaternion"].shape != (*expected, 4)
                    or tensors["valid"].shape != expected):
                raise ValueError(f"Noise cache shape disagrees with corpus row: {path}")
            variants = expected[0]
            counts.append(variants)
            offsets.append(total_variants)
            for variant in range(variants):
                frame_offsets.append(total_frames)
                variant_frames.append(row["frames"])
                total_frames += row["frames"]
                q.append(tensors["q"][variant].float())
                position.append(tensors["root_position"][variant].float())
                quaternion.append(tensors["root_quaternion"][variant].float())
                valid.append(tensors["valid"][variant].bool())
            total_variants += variants
            variant_ids.append(list(payload["variant_ids"]))
            source_digests.append({
                item["variant_id"]: item["sha256"] for item in payload.get("sources", [])
            })
            paths.append(str(path.resolve()))
            manifest_hashes.add(sha256_file(path))
        self.variant_counts = torch.tensor(counts, dtype=torch.long, device=self.device)
        self.variant_offsets = torch.tensor(offsets, dtype=torch.long, device=self.device)
        self.frame_offsets = torch.tensor(frame_offsets, dtype=torch.long, device=self.device)
        self.variant_frame_offsets = self.frame_offsets
        self.variant_frame_counts = torch.tensor(
            variant_frames, dtype=torch.long, device=self.device
        )
        self.q = (torch.cat(q).to(self.device) if q
                  else torch.empty(0, 27, device=self.device))
        self.root_position = (torch.cat(position).to(self.device) if position
                              else torch.empty(0, 3, device=self.device))
        self.root_quaternion = (torch.cat(quaternion).to(self.device) if quaternion
                                else torch.empty(0, 4, device=self.device))
        self.valid = (torch.cat(valid).to(self.device) if valid
                      else torch.empty(0, dtype=torch.bool, device=self.device))
        self.variant_ids, self.source_digests, self.paths = variant_ids, source_digests, paths
        self.parent_count = sum(count > 0 for count in counts)
        self.variant_count = sum(counts)
        self.cache_paths = sorted(set(path for path in paths if path is not None))
        local_digest = hashlib.sha256(
            "".join(sorted(manifest_hashes)).encode("ascii")
        ).hexdigest()
        manifest = getattr(corpus, "manifest", {})
        self.cache_digest = (manifest.get("noise_manifest") or {}).get(
            "manifest_sha256", local_digest
        )
        self.manifest_sha256 = self.cache_digest
        self.position = self.rotation = None
        if skeleton is not None:
            # These are fixed input states, not model predictions. Compute FK
            # once on the loading GPU instead of repeating it in each step.
            from .features import quaternion_to_matrix
            nodes = len(skeleton.link_names)
            self.position = torch.empty(len(self.q), nodes, 3, device=self.device)
            self.rotation = torch.empty(len(self.q), nodes, 3, 3, device=self.device)
            with torch.no_grad():
                for start in range(0, len(self.q), 4096):
                    end = start+4096
                    quaternion = self.root_quaternion[start:end].clone()
                    identity = quaternion.new_tensor((1., 0., 0., 0.))
                    quaternion = torch.where(self.valid[start:end, None], quaternion, identity)
                    position, rotation = skeleton(
                        self.q[start:end], self.root_position[start:end], quaternion_to_matrix(quaternion))
                    self.position[start:end] = position
                    self.rotation[start:end] = rotation

    def has_noise(self, clip_index: torch.Tensor) -> torch.Tensor:
        return self.variant_counts.index_select(0, clip_index.long()) > 0

    @torch.no_grad()
    def gather(self, clip_index: torch.Tensor, source_frame: torch.Tensor):
        """Uniformly choose one parent variant and gather its aligned frames.

        ``source_frame`` is [N,T] in the paired reference's local 25Hz clock.
        Endpoint holding is already encoded by the sampler.
        """
        clip_index, source_frame = clip_index.long(), source_frame.long()
        if clip_index.shape != source_frame.shape[:1]:
            raise ValueError("clip_index must match gathered batch rows")
        counts = self.variant_counts.index_select(0, clip_index)
        choice = (torch.rand(len(clip_index), device=self.device)
                  *counts.float()).long().clamp_max(counts-1)
        variant = self.variant_offsets.index_select(0, clip_index)+choice
        frame_count = self.variant_frame_counts.index_select(0, variant)
        frames = (
            self.frame_offsets.index_select(0, variant)[:, None]
            + source_frame.clamp_min(0).clamp_max(frame_count[:, None]-1)
        )
        flat = frames.reshape(-1)
        result = dict(
            q=self.q.index_select(0, flat).reshape(*source_frame.shape, 27),
            root_position=self.root_position.index_select(0, flat).reshape(
                *source_frame.shape, 3),
            root_quaternion=self.root_quaternion.index_select(0, flat).reshape(
                *source_frame.shape, 4),
            valid=self.valid.index_select(0, flat).reshape(source_frame.shape),
            variant=variant,
        )
        if self.position is not None:
            result["position"] = self.position.index_select(0, flat).reshape(*source_frame.shape, -1, 3)
            result["rotation"] = self.rotation.index_select(0, flat).reshape(*source_frame.shape, -1, 3, 3)
        return result
