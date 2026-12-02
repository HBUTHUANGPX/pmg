"""Read-only structural audit for an md_pmg Z-up positions v3 cache."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import multiprocessing
from pathlib import Path
import sys
import time

import torch
from tqdm import tqdm

from md_pmg.data import observation_indices, sha256

_CACHE = None


def _check(condition, message):
    if not condition:
        raise ValueError(message)

def _finite(value, label=None):
    try:
        passed = bool(torch.isfinite(torch.as_tensor(value)).all())
    except (TypeError, ValueError, RuntimeError):
        passed = False
    if label is not None:
        _check(passed, f"non-finite or missing tensor: {label}")
    return passed

def _initialize(cache):
    global _CACHE
    _CACHE = Path(cache)
    torch.set_num_threads(1)

def _audit(task):
    row, originals = task
    variants = row["variants"]
    _check(variants and row["id"] == variants[0]["id"],
           f"first variant must be the original source variant: {row['id']}")
    _check(len(variants) == len(originals), f"variant count mismatch: {row['id']}")
    stats = dict.fromkeys(("variants", "bytes", "captures", "excluded",
                           "max_triangles", "max_pieces", "max_faces"), 0)
    for variant, original in zip(variants, originals, strict=True):
        clip_id = variant["id"]
        _check(clip_id == original["id"], f"ERP variant ID/order mismatch: {clip_id}")
        path = _CACHE / variant["path"]
        _check(sha256(path) == variant["cache_sha256"], f"payload sha256 mismatch: {clip_id}")
        payload = torch.load(path, weights_only=False, map_location="cpu", mmap=True)
        _check(payload["id"] == clip_id, f"payload ID mismatch: {clip_id}")
        _check(payload["source_sha256"] == row["source_sha256"], f"payload source hash mismatch: {clip_id}")
        frames = row["frames"]
        _check(payload["support_height"].shape == (frames, 4), f"support_height shape mismatch: {clip_id}")
        _check(payload["support_id"].shape == (frames, 4) and payload["support_id"].dtype == torch.int64,
               f"support_id shape/dtype mismatch: {clip_id}")
        _check(payload["observation_index"].shape == (frames, 3), f"observation_index shape mismatch: {clip_id}")
        _finite(payload["support_height"], f"support_height {clip_id}")
        if clip_id == row["id"]:
            _check(payload["position"].shape == (frames, 32, 3)
                   and payload["rotation"].shape == (frames, 32, 3, 3)
                   and payload["q"].shape == (frames, 27), f"motion shape mismatch: {clip_id}")
            for key in ("position", "rotation", "q"):
                _finite(payload[key], f"{key} {clip_id}")
        else:
            _check(not any(key in payload for key in ("position", "rotation", "q")),
                   f"sidecar contains motion fields: {clip_id}")
        erp_path = Path(variant.get("erp_cache", payload.get("erp_cache", original["cache"])))
        _check(erp_path.is_absolute() and erp_path.is_file(), f"missing/relative ERP cache: {clip_id}")
        _check(sha256(erp_path) == original["cache_sha256"], f"ERP sha256 mismatch: {clip_id}")
        erp = torch.load(erp_path, weights_only=False, map_location="cpu", mmap=True)
        depth, valid = erp["depth"], erp["valid"]
        if "erp_cache" not in variant and ("depth" in payload or "valid" in payload):
            _check("depth" in payload and "valid" in payload,
                   f"incomplete embedded ERP: {clip_id}")
            _check(torch.equal(payload["depth"], depth) and torch.equal(payload["valid"], valid),
                   f"embedded ERP differs from source: {clip_id}")
        _check(valid.dtype == torch.bool, f"ERP valid dtype mismatch: {clip_id}")
        _check(depth.shape == valid.shape and depth.shape[1:] == (40, 40),
               f"ERP depth/valid shape mismatch: {clip_id}")
        _check(bool(torch.isfinite(depth[valid]).all()) and bool((depth[valid] >= 0).all()),
               f"invalid finite ERP depth: {clip_id}")
        expected_index = observation_indices(erp["frame"], frames)
        _check(torch.equal(expected_index, payload["observation_index"]),
               f"observation index mismatch: {clip_id}")
        identity = original["source_identity"]["scene"]
        _check(variant["scene_object"] == identity.get("object")
               and variant["scene_object_sha256"] == identity.get("object_sha256"),
               f"scene identity mismatch: {clip_id}")
        scene = payload["scene"]
        planes = scene["planes"]
        _check(isinstance(planes, list) and all(_finite(x) for x in planes), f"non-finite scene planes: {clip_id}")
        _check(_finite(scene["floor"]), f"non-finite scene floor: {clip_id}")
        _check(_finite(scene["triangles"]), f"non-finite scene triangles: {clip_id}")
        stats["variants"] += 1
        stats["bytes"] += path.stat().st_size
        stats["captures"] += len(depth)
        stats["excluded"] += scene["excluded"]
        stats["max_triangles"] = max(stats["max_triangles"], len(scene["triangles"]))
        stats["max_pieces"] = max(stats["max_pieces"], len(planes))
        stats["max_faces"] = max(stats["max_faces"], max((len(x) for x in planes), default=0))
    return stats

def _load_json(path, label):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"cannot read {label} {path}: {error}") from error

def _validate(cache, workers):
    cache = Path(cache).resolve()
    manifest_path = cache / "manifest.json"
    manifest = _load_json(manifest_path, "cache manifest")
    _check(manifest.get("schema") == "md_pmg.positions.v3" and manifest.get("coordinate_frame") == "z_up",
           f"requires positions.v3 z_up cache: {manifest.get('schema')!r}")
    _check(manifest.get("fps") == 25, "cache fps must be 25")
    motion_path, erp_manifest_path = Path(manifest["motion_manifest"]), Path(manifest["erp_manifest"])
    _check(manifest.get("motion_manifest_sha256") == sha256(motion_path), "motion manifest sha256 mismatch")
    _check(manifest.get("erp_manifest_sha256") == sha256(erp_manifest_path), "ERP manifest sha256 mismatch")
    motion = _load_json(motion_path, "motion manifest")
    erp_manifest = _load_json(erp_manifest_path, "ERP manifest")
    rows = manifest.get("records", [])
    row_ids = [row["id"] for row in rows]
    _check(len(set(row_ids)) == len(row_ids), "duplicate manifest IDs")
    expected = [(record["id"], split) for split in ("train", "validation") for record in motion[split]]
    excluded_ids = set(manifest.get("selection", {}).get("excluded_ids", []))
    expected = [(clip_id, split) for clip_id, split in expected if clip_id not in excluded_ids]
    actual = [(row["id"], row["split"]) for row in rows]
    _check(len(set(expected)) == len(expected), "duplicate motion manifest IDs")
    _check(set(actual) == set(expected) and Counter(actual) == Counter(expected),
           "manifest IDs/splits/counts do not match motion manifest")
    _check(all(isinstance(row["frames"], int) and row["frames"] > 0 for row in rows),
           "manifest frame counts must be positive integers")
    sources = {record["id"]: record for record in erp_manifest["records"]}
    _check(len(sources) == len(erp_manifest["records"]), "duplicate ERP manifest IDs")
    tasks = [(row, [sources[row["id"]]] if len(row["variants"]) == 1 else
              sources[row["id"]].get("variants", [sources[row["id"]]])) for row in rows]
    tasks = [(row, [dict(entry, cache=str((erp_manifest_path.parent / entry["cache"]).resolve()))
                    for entry in originals]) for row, originals in tasks]
    started = time.perf_counter()
    results = []
    if workers == 1:
        _initialize(cache)
        results = [_audit(task) for task in tqdm(tasks, desc="Verify cache", unit="clip")]
    else:
        executor = ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn"),
                                       initializer=_initialize, initargs=(str(cache),))
        try:
            futures = {executor.submit(_audit, task): task[0]["id"] for task in tasks}
            with tqdm(total=len(futures), desc="Verify cache", unit="clip") as progress:
                for future in as_completed(futures):
                    try:
                        results.append(future.result())
                    except Exception as error:
                        raise ValueError(f"{futures[future]}: {error}") from error
                    progress.update()
        except BaseException:
            executor.shutdown(wait=False, cancel_futures=True)
            raise
        executor.shutdown(wait=True)
    report = dict(status="passed", clips=len(rows),
                  variants=sum(result["variants"] for result in results),
                  split=dict(Counter(row["split"] for row in rows)),
                  frames_25hz=sum(row["frames"] for row in rows),
                  bytes=sum(result["bytes"] for result in results), captures=sum(result["captures"] for result in results),
                  excluded=sum(result["excluded"] for result in results),
                  max_triangles=max(result["max_triangles"] for result in results),
                  max_pieces=max(result["max_pieces"] for result in results), max_faces=max(result["max_faces"] for result in results),
                  seconds=round(time.perf_counter()-started, 3), manifest_sha256=sha256(manifest_path),
                  checks=["manifest_ids_splits_counts", "payload_sha256", "ERP_sha256",
                          "finite_motion_and_scene_values", "ERP_indexes", "scene_identity", "original_variant_first"])
    return report

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", required=True)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    cache, output = Path(args.cache).resolve(), Path(args.output).resolve()
    if output == cache or cache in output.parents:
        parser.error("--output must be outside the read-only cache")
    if not output.parent.is_dir():
        parser.error("--output parent directory does not exist")
    try:
        report = _validate(cache, args.workers)
        output.write_text(json.dumps(report, indent=2) + "\n")
    except Exception as error:
        print(f"cache validation failed: {error}", file=sys.stderr)
        return 1
    print(json.dumps({key: report[key] for key in ("status", "clips", "variants", "split", "seconds")}))
    return 0
if __name__ == "__main__":
    raise SystemExit(main())
