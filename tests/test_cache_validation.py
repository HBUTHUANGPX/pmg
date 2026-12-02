import hashlib
import json
from pathlib import Path
import subprocess
import sys

import pytest
import torch

from md_pmg.data import observation_indices


SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "validate_cache.py"


def _digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _json(path, value):
    path.write_text(json.dumps(value))
    return _digest(path)


def _scene():
    return {
        "planes": [torch.tensor([[0., 0., 1., 0.], [0., 1., 0., 0.]])],
        "floor": 0.0,
        "triangles": torch.zeros(3, 3, 3),
        "excluded": 0,
    }


def _erp(path, frames):
    frame = torch.tensor((0, 2, 4, 6), dtype=torch.int64)
    depth = torch.zeros(4, 40, 40)
    valid = torch.zeros(4, 40, 40, dtype=torch.bool)
    valid[:, 0, 0] = True
    depth[~valid] = -1
    torch.save(dict(frame=frame, depth=depth, valid=valid), path)
    return observation_indices(frame, frames)


def _payload(path, clip_id, source_hash, frames, erp_path, original=False):
    value = {
        "id": clip_id,
        "source": f"{clip_id}-source.npz",
        "source_sha256": source_hash,
        "support_height": torch.zeros(frames, 4),
        "support_id": torch.zeros(frames, 4, dtype=torch.int64),
        "observation_index": _erp(erp_path, frames),
        "scene": _scene(),
        "erp_cache": str(erp_path),
    }
    if original:
        value.update(
            position=torch.zeros(frames, 32, 3),
            rotation=torch.eye(3).expand(frames, 32, 3, 3),
            q=torch.zeros(frames, 27),
        )
    torch.save(value, path)
    return _digest(path)


def _cache(tmp_path):
    cache = tmp_path / "cache"
    cache.mkdir()
    source_hash = "source-sha256"
    scene = {"object": "object.obj", "object_sha256": "object-sha256"}
    motion = {"train": [{"id": "clip-a"}], "validation": [{"id": "clip-b"}]}
    erp_records, rows = [], []
    for clip_id, split, variants in (
        ("clip-a", "train", (("clip-a", True), ("clip-a-aug", False))),
        ("clip-b", "validation", (("clip-b", True),)),
    ):
        entries = []
        for variant_id, original in variants:
            payload_path = cache / f"{variant_id}.pt"
            erp_path = tmp_path / f"{variant_id}-erp.pt"
            payload_hash = _payload(payload_path, variant_id, source_hash, 4, erp_path, original)
            entries.append({
                "id": variant_id,
                "path": payload_path.name,
                "cache_sha256": payload_hash,
                "scene_object": scene["object"],
                "scene_object_sha256": scene["object_sha256"],
            })
            erp_records.append({
                "id": variant_id,
                "cache": str(erp_path),
                "cache_sha256": _digest(erp_path),
                "source_identity": {"source_sha256": source_hash, "scene": scene},
            })
        rows.append({
            "id": clip_id,
            "split": split,
            "frames": 4,
            "source_sha256": source_hash,
            "path": entries[0]["path"],
            "variants": entries,
        })
    # Nested variants model one source clip with its selected ERP augmentations.
    by_id = {row["id"]: row for row in erp_records}
    sdk_erp_records = [
        dict(by_id["clip-a"], variants=[by_id["clip-a"], by_id["clip-a-aug"]]),
        by_id["clip-b"],
    ]
    erp_path = tmp_path / "erp-manifest.json"
    motion_path = tmp_path / "motion-manifest.json"
    erp_hash = _json(erp_path, {"records": sdk_erp_records})
    motion_hash = _json(motion_path, motion)
    manifest = {
        "schema": "md_pmg.positions.v3", "coordinate_frame": "z_up",
        "fps": 25,
        "motion_manifest": str(motion_path),
        "motion_manifest_sha256": motion_hash,
        "erp_manifest": str(erp_path),
        "erp_manifest_sha256": erp_hash,
        "records": rows,
    }
    _json(cache / "manifest.json", manifest)
    return cache


def _run(cache, output, workers=2):
    return subprocess.run(
        (sys.executable, str(SCRIPT), "--cache", str(cache),
         "--workers", str(workers), "--output", str(output)),
        text=True, capture_output=True,
    )


def test_valid_v3_cache(tmp_path):
    cache, output = _cache(tmp_path), tmp_path / "report.json"
    result = _run(cache, output)
    assert result.returncode == 0, result.stderr
    report = json.loads(output.read_text())
    assert report["status"] == "passed"
    assert (report["clips"], report["variants"]) == (2, 3)
    assert report["split"] == {"train": 1, "validation": 1}
    assert (report["max_triangles"], report["max_pieces"], report["max_faces"]) == (3, 1, 2)


def test_filtered_selection_and_manifest_erp_override_are_valid(tmp_path):
    cache, output = _cache(tmp_path), tmp_path/"report.json"
    path = cache/"manifest.json"
    manifest = json.loads(path.read_text())
    manifest['selection'] = dict(excluded_ids=['clip-b'])
    manifest['records'] = manifest['records'][:1]
    erp_path = Path(manifest['erp_manifest'])
    erp_manifest = json.loads(erp_path.read_text())
    for variant, entry in zip(manifest['records'][0]['variants'], erp_manifest['records'][0]['variants']):
        old = torch.load(entry['cache'], weights_only=False)
        old['depth'][old['valid']] = 3.
        new_path = tmp_path/(variant['id']+'-view29.pt')
        torch.save(old, new_path)
        variant['erp_cache'] = str(new_path)
        entry['cache'] = str(new_path)
        entry['cache_sha256'] = _digest(new_path)
    manifest['erp_manifest_sha256'] = _json(erp_path, erp_manifest)
    _json(path, manifest)
    result = _run(cache, output, workers=1)
    assert result.returncode == 0, result.stderr
    assert json.loads(output.read_text())['clips'] == 1


@pytest.mark.parametrize('base_only', [False, True])
def test_valid_embedded_erp_cache(tmp_path, base_only):
    cache, output = _cache(tmp_path), tmp_path / "report.json"
    manifest_path = cache / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    for row in manifest["records"]:
        if base_only:
            row['variants'] = row['variants'][:1]
        for entry in row["variants"]:
            path = cache / entry["path"]
            value = torch.load(path, weights_only=False)
            erp = torch.load(value.pop("erp_cache"), weights_only=False)
            value.update(depth=erp["depth"], valid=erp["valid"])
            torch.save(value, path)
            entry["cache_sha256"] = _digest(path)
    _json(manifest_path, manifest)
    result = _run(cache, output)
    assert result.returncode == 0, result.stderr


def test_altered_payload_is_rejected(tmp_path):
    cache, output = _cache(tmp_path), tmp_path / "report.json"
    path = cache / "clip-a.pt"
    payload = torch.load(path, weights_only=False)
    payload["support_height"][0, 0] = -torch.inf
    torch.save(payload, path)
    result = _run(cache, output)
    assert result.returncode != 0
    assert "payload sha256 mismatch" in result.stderr
    assert not output.exists()


def test_rehashed_altered_index_is_rejected(tmp_path):
    cache, output = _cache(tmp_path), tmp_path / "report.json"
    path = cache / "clip-a-aug.pt"
    payload = torch.load(path, weights_only=False)
    payload["observation_index"][0, 0] += 1
    torch.save(payload, path)
    manifest_path = cache / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["records"][0]["variants"][1]["cache_sha256"] = _digest(path)
    _json(manifest_path, manifest)
    result = _run(cache, output)
    assert result.returncode != 0
    assert "observation index mismatch" in result.stderr
    assert not output.exists()


@pytest.mark.parametrize("field", ("floor", "triangles"))
def test_rehashed_nonfinite_scene_is_rejected(tmp_path, field):
    cache, output = _cache(tmp_path), tmp_path / "report.json"
    path = cache / "clip-a.pt"
    payload = torch.load(path, weights_only=False)
    if field == "floor":
        payload["scene"]["floor"] = float("inf")
    else:
        payload["scene"]["triangles"][1, 2, 0] = torch.inf
    torch.save(payload, path)
    manifest_path = cache / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["records"][0]["variants"][0]["cache_sha256"] = _digest(path)
    _json(manifest_path, manifest)
    result = _run(cache, output)
    assert result.returncode != 0
    assert f"non-finite scene {field}" in result.stderr
    assert not output.exists()
