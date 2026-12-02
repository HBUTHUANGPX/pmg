import copy
import hashlib
import json
from pathlib import Path

import pytest
import torch
import numpy as np

from md_pmg.erp_camera import CameraMount
from md_mogen.erp_cache import SENSOR_FILES, digest, json_digest

from md_pmg.pbfm_cache import (
    PbfmCacheError,
    finalize_pbfm_cache,
    load_base_erp_contract,
    load_pbfm_scene,
    _process_reference,
    reference_source_identity,
)


ROOT = Path(__file__).resolve().parents[3]
URDF = ROOT / "infra/md-assets/robots/rx/rx_p2_27dof_1014/rx_p2_27dof_1014_nohead.urdf"


def _json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, sort_keys=True))
    return path


def _sensor_dir(tmp_path):
    root = tmp_path / "sensors"
    root.mkdir()
    for index, name in enumerate(SENSOR_FILES):
        (root / f"{name}.py").write_text(f"# sensor fixture {index}\n")
    sensors = {name: digest(root / f"{name}.py") for name in SENSOR_FILES}
    return root, sensors


def _base_erp(tmp_path):
    sensors_dir, sensors = _sensor_dir(tmp_path)
    view = CameraMount(29.0).metadata()
    erp_path = tmp_path / "old-erp" / "clip.pt"
    erp_path.parent.mkdir()
    torch.save({
        "view": view,
        "calibration_identity": sensors,
        "frame": torch.tensor((0, 5), dtype=torch.int64),
    }, erp_path)
    manifest = {
        "schema": "md_mogen.erp.v1",
        "contract": {
            "sensors": sensors,
            "calibration_identity": sensors,
            "view": view,
            "urdf_sha256": digest(URDF),
            "lf_waist": view["lf_waist"],
            "rf_baseline": view["rf_baseline"],
        },
        "records": [{
            "id": "old",
            "cache": "clip.pt",
            "cache_sha256": digest(erp_path),
            "source_identity": {"reference_sha256": "old", "scene_sha256": "old-scene"},
        }],
    }
    manifest_path = _json(tmp_path / "old-erp" / "manifest.json", manifest)
    return sensors_dir, sensors, view, manifest_path


def test_boxes_keep_real_gap_and_exact_closed_components(tmp_path):
    terrain = tmp_path / "terrain.json"
    _json(terrain, {
        "units": "m",
        "up_axis": "Z",
        "ground_z_m": 0.0,
        "boxes": [
            {"name": "left", "center_m": [0.0, 0.0, 0.5],
             "size_m": [1.0, 1.0, 1.0], "yaw_rad": 0.0},
            {"name": "right", "center_m": [1.5, 0.0, 0.5],
             "size_m": [1.0, 1.0, 1.0], "yaw_rad": 0.0},
        ],
    })
    scene = load_pbfm_scene(terrain)
    assert scene["triangles"].shape == (26, 3, 3)
    assert scene["triangle_owners"].tolist() == [0, 0] + [1]*12 + [2]*12
    assert [plane.shape for plane in scene["planes"]] == [(6, 4), (6, 4)]

    from md_pmg.geometry import support_query
    points = torch.tensor([
        [0.0, 0.0, 2.0],
        [0.75, 0.0, 2.0],
        [1.5, 0.0, 2.0],
        [3.0, 0.0, 2.0],
    ])
    height, owner = support_query(points, scene)
    torch.testing.assert_close(height, torch.tensor([1.0, 0.0, 1.0, 0.0]))
    assert owner.tolist() == [1, 0, 2, 0]
    # A hull would add a top surface over the floor gap and change these owners.
    assert not torch.isin(owner[1], torch.tensor((1, 2))).item()


def test_head29_contract_is_exact_and_sidecar_mismatch_is_rejected(tmp_path):
    _, sensors, view, manifest = _base_erp(tmp_path)
    loaded = load_base_erp_contract(
        manifest, sensor_dir=tmp_path / "sensors"
    )
    assert loaded["view"] == CameraMount(29.0).metadata()
    assert loaded["calibration_identity"] == sensors

    payload_path = manifest.parent / "clip.pt"
    payload = torch.load(payload_path, weights_only=True)
    payload["view"] = dict(payload["view"], head_pitch_down_deg=20.0)
    torch.save(payload, payload_path)
    with pytest.raises(PbfmCacheError, match="sidecar view"):
        load_base_erp_contract(manifest, sensor_dir=tmp_path / "sensors")


def _minimal_erp(path, view, sensors):
    torch.save({
        "view": view,
        "calibration_identity": sensors,
        "frame": torch.tensor((0, 5), dtype=torch.int64),
        "source_identity": {"reference_sha256": "reference-sha", "scene_sha256": "scene"},
        "content_sha256": "fixture",
    }, path)


def _merge_fixture(tmp_path, *, old_id="old", missing=False):
    tmp_path.mkdir(parents=True, exist_ok=True)
    sensors_dir, sensors, view, old_erp_manifest = _base_erp(tmp_path)
    old_cache = tmp_path / "old-cache"
    new_cache = tmp_path / "new-cache"
    new_erp = tmp_path / "new-erp"
    old_cache.mkdir()
    new_cache.mkdir()
    new_erp.mkdir()

    old_clip = old_cache / "old.pt"
    torch.save({"position": torch.zeros(4, 32, 3), "q": torch.zeros(4, 27)}, old_clip)
    old_motion = _json(tmp_path / "old-motion" / "manifest.json", {
        "body_names": ["base_link"],
        "train": [{"id": old_id, "cache": str(old_clip), "frames": 8}], "validation": [],
    })
    old_erp_path = old_erp_manifest.parent / "clip.pt"
    _json(old_cache / "manifest.json", {
        "records": [{
            "id": old_id,
            "path": "old.pt",
            "split": "train",
            "frames": 4,
            "variants": [{"id": "old", "path": "old.pt"}],
        }],
        "erp_manifest": str(old_erp_manifest),
        "motion_manifest": str(old_motion),
    })

    new_clip = new_cache / "clips" / "ne" / "new.pt"
    new_clip.parent.mkdir(parents=True)
    torch.save({"position": torch.zeros(4, 32, 3), "q": torch.zeros(4, 27)}, new_clip)
    new_erp_path = new_erp / "new.pt"
    _minimal_erp(new_erp_path, view, sensors)
    row = {
        "id": "new",
        "path": str(new_clip),
        "split": "train",
        "frames": 4,
        "source": "/source/reference.npz",
        "source_sha256": "reference-sha",
        "variants": [{
            "id": "new",
            "path": str(new_clip),
            "erp_cache": str(new_erp_path),
            "erp_cache_sha256": digest(new_erp_path),
        }],
    }
    receipt = new_cache / "receipts" / "new.json"
    _json(receipt, {"clip_path": str(new_clip), "erp_cache": str(new_erp_path)})
    inputs = tmp_path / "reference-inputs"
    _json(inputs / "manifest.json", {"train": [{"id": "new", "frames": 8}]})
    contract = {
        "world": 1,
        "base_erp_manifest": str(old_erp_manifest),
        "base_erp_manifest_sha256": digest(old_erp_manifest),
        "view": view,
        "calibration_identity": sensors,
        "sensors": sensors,
        "reference_index": str(inputs / "index.json"),
        "reference_index_sha256": "index",
        "references_sha256": "references",
        "scene_sha256": "scene",
        "scene_source": "/scene/terrain.json",
        "floor_z": 0.0,
        "urdf_sha256": digest(URDF),
    }
    _json(new_cache / "prepare-contract.json", contract)
    _json(new_cache / "prepare-plan.json", {
        "world": 1,
        "ids": ["new"],
        "rank_ids": ["new"],
        "contract_sha256": json_digest(contract),
    })
    if missing:
        row["path"] = str(tmp_path / "missing.pt")
        row["variants"][0]["path"] = row["path"]
    _json(new_cache / "shard-00000-of-00001.json", {
        "contract_sha256": json_digest(contract),
        "records": {"new": row},
        "failures": [],
    })
    assert old_erp_path.is_file()
    return {
        "output": str(new_cache),
        "merge_base": str(old_cache),
        "final_output": str(tmp_path / "combined"),
        "urdf": str(URDF),
        "sensor_dir": str(sensors_dir),
        "verify_views": True,
    }


def test_reference_conversion_uses_root_only_for_audit_and_real_reference_schema(tmp_path, skeleton):
    scene_path = _json(tmp_path / "terrain.json", {
        "units": "m", "up_axis": "Z", "ground_z_m": 0.,
        "boxes": [{"name": "step", "center_m": [1., 0., .1],
                   "size_m": [.2, 1., .2], "yaw_rad": 0.}],
    })
    scene = load_pbfm_scene(scene_path)
    frames = 64
    prepared = dict(joint_pos=np.zeros((frames, 27)), fps=np.asarray(50.),
                    body_pos_w=np.tile([[[0., 0., .7]]], (frames, 1, 1)),
                    body_quat_w=np.tile([[[1., 0., 0., 0.]]], (frames, 1, 1)))
    record = dict(id="reference", source={"sha256": "reference-hash"})
    reference = dict(source_path=str(tmp_path / "original-reference.npz"),
                     source_descriptor=record["source"])
    view = CameraMount(29).metadata()
    base = dict(view=view, calibration_identity={}, contract={"urdf_sha256": "urdf"})

    class Scanner:
        device = torch.device("cpu")

        def scan(self, camera_position, camera_rotation, positions, rotations, floor):
            shape = (len(positions), 40, 40)
            return dict(depth=torch.full(shape, .5), valid=torch.ones(shape, dtype=torch.bool),
                        occluded=torch.zeros(shape, dtype=torch.bool),
                        camera_position=camera_position, camera_rotation=camera_rotation)

    result = _process_reference(
        (record, reference, prepared), output=tmp_path / "cache", erp_root=tmp_path / "erp",
        scene=scene, skeleton=skeleton, scanner=Scanner(), mount=CameraMount(29), base=base,
        urdf_sha="urdf", source_identity=reference_source_identity, chunk_frames=128,
    )
    assert result["clip"]["source_sha256"] == "reference-hash"
    assert result["clip"]["q"].shape == (32, 27)
    assert result["audit"]["status"] == "keep"
    assert result["motion_class"] == "flat"


def test_merge_preserves_absolute_paths_and_attaches_noise_without_rows(tmp_path):
    config = _merge_fixture(tmp_path)
    noise = tmp_path / "noise.pt"
    torch.save({"q": torch.zeros(2, 27)}, noise)
    noise_manifest = _json(tmp_path / "noise" / "manifest.json", {
        "records": [{"id": "new/P01", "parent_id": "new", "path": str(noise)}],
    })
    config["noise_cache"] = str(noise_manifest)
    manifest_path = finalize_pbfm_cache(config)
    manifest = json.loads(manifest_path.read_text())

    assert manifest["counts"] == {
        "total": 2, "pbfm_reference": 1, "legacy": 1,
        "train": 2, "validation": 0,
    }
    assert all(Path(row["path"]).is_absolute() for row in manifest["records"])
    assert all(Path(entry["path"]).is_absolute()
               for row in manifest["records"] for entry in row["variants"])
    assert all(Path(entry["erp_cache"]).is_absolute()
               for row in manifest["records"] for entry in row["variants"])
    new = next(row for row in manifest["records"] if row["id"] == "new")
    assert new["noise_cache"] == str(noise)
    assert manifest["noise_manifest"]["records"] == 1
    erp = json.loads(Path(manifest["erp_manifest"]).read_text())
    assert all(Path(row["cache"]).is_absolute() for row in erp["records"])
    assert erp["coverage"]["completed_by_source"] == {"legacy": 1, "pbfm_reference": 1}


def test_merge_rejects_id_collision_and_missing_concrete_clip(tmp_path):
    collision = _merge_fixture(tmp_path / "collision", old_id="new")
    with pytest.raises(PbfmCacheError, match="id collision"):
        finalize_pbfm_cache(collision)

    missing = _merge_fixture(tmp_path / "missing", missing=True)
    with pytest.raises(FileNotFoundError, match="Missing clip payload"):
        finalize_pbfm_cache(missing)
