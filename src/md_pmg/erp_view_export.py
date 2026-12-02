"""Rescan selected existing scenes without rewriting motion, FK or geometry."""

import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import copy
import itertools
import json
from pathlib import Path
import time

import torch
import yaml

from md_mogen.erp_cache import (_atomic, _world_links, digest, json_digest,
                               robot_visuals, tensor_digest, sensor_directory, SENSOR_FILES)
from .erp_camera import CameraMount
from .erp_scan import ERPScanner


def overlay_manifest(original, observations, published_output, erp_manifest_hash, view):
    result = copy.deepcopy(original)
    published_output = Path(published_output)
    for row in result['records']:
        for variant in row.get('variants', [row]):
            entry = observations[variant['id']]
            variant.update(erp_cache=str(published_output/'erp'/entry['cache']),
                           erp_cache_sha256=entry['cache_sha256'])
    result.update(erp_manifest=str(published_output/'erp/manifest.json'),
                  erp_manifest_sha256=erp_manifest_hash, erp_view=view)
    return result


def _write_capture(path, payload):
    payload['content_sha256'] = tensor_digest(payload)
    _atomic(path, payload, tensor=True)
    return dict(cache_sha256=digest(path), content_sha256=payload['content_sha256'])


@torch.no_grad()
def export(settings, limit=0):
    torch.set_num_threads(settings.get('cpu_threads', 2))
    cache = Path(settings['cache'])
    original = json.loads((cache/'manifest.json').read_text())
    if original.get('coordinate_frame') != 'z_up':
        raise ValueError('Rescanning requires the Z-up motion/scene cache')
    motion_manifest = Path(settings.get('motion_header', original['motion_manifest']))
    motion = json.loads(motion_manifest.read_text())
    motion_root = motion_manifest.parent
    raw_records = {r['id']: r for split in ('train', 'validation') for r in motion.get(split, [])}
    erp_manifest = Path(original['erp_manifest'])
    old_erp = json.loads(Path(settings.get('erp_index', erp_manifest)).read_text())
    if old_erp.get('source_manifest_sha256', original['erp_manifest_sha256']) != original['erp_manifest_sha256']:
        raise ValueError('ERP index does not belong to the selected source manifest')
    if digest(settings['urdf']) != original['urdf_sha256']:
        raise ValueError('Scan URDF differs from the cached motion skeleton')
    sensors = {name: digest(sensor_directory(settings.get('sensor_dir'))/(name+'.py')) for name in SENSOR_FILES}
    if sensors != old_erp['contract']['sensors']:
        raise ValueError('Camera calibration/sensor code differs from the source cache')
    source_erp = {entry['id']: entry for row in old_erp['records']
                  for entry in row.get('variants', [row])}
    selected = original['records'][:limit] if limit else original['records']
    if limit:
        original = dict(original, records=selected)
    output = Path(settings['output'])
    output.mkdir(parents=True, exist_ok=True)
    published = settings.get('published_output', str(output))
    device = torch.device(settings.get('device', 'cuda'))
    joint_skeleton, body_indices = None, None
    if any(raw_records[row['id']].get('source_format') == 'pbfm_reference_npz' for row in selected):
        from .skeleton import Skeleton
        joint_skeleton = Skeleton(settings['urdf']).to(device)
        body_indices = torch.tensor([joint_skeleton.link_names.index(name) for name in motion['body_names']],
                                    dtype=torch.long, device=device)
    mount = CameraMount(settings.get('head_pitch_down_deg', 29.)).to(device=device, dtype=torch.float32)
    view = mount.metadata()
    contract = copy.deepcopy(old_erp['contract'])
    contract.update(view=view, lf_waist=view['lf_waist'],
                    exporter_sha256=digest(__file__),
                    implementation_sha256={name: digest(Path(__file__).with_name(name+'.py'))
                                           for name in ('erp_camera', 'erp_scan', 'erp_feed', 'erp_view_export')},
                    selection_sha256=json_digest([r['id'] for r in selected]),
                    source_erp_manifest_sha256=original['erp_manifest_sha256'])
    identity = json_digest(contract)
    contract_path = output/'erp/contract.json'
    if contract_path.exists() and json.loads(contract_path.read_text()) != contract:
        raise ValueError('Existing output belongs to a different view or selection')
    _atomic(contract_path, contract)
    visuals, _ = robot_visuals(settings['urdf'], motion['body_names'])
    scanner = ERPScanner(visuals, device=device, sensor_dir=settings.get('sensor_dir'))
    waist = motion['body_names'].index('waist_pitch_link')
    chunk = settings.get('chunk_frames', 128)
    expected_variants = sum(len(r.get('variants', [r])) for r in selected)
    pending = deque()
    records, observations = [], {}
    counts = dict(clips=0, variants=0, captures=0, resumed_variants=0)
    timings = dict(motion_io_and_transfer=0., scene_io_and_bvh=0., render_and_copy=0., writer_wait=0.)
    started = time.perf_counter()

    def finish_one():
        tick = time.perf_counter()
        future, entry = pending.popleft()
        entry.update(future.result())
        timings['writer_wait'] += time.perf_counter()-tick

    def progress(status):
        _atomic(output/'progress.json', dict(status=status, **counts,
                total_clips=len(selected), total_variants=expected_variants,
                elapsed_seconds=time.perf_counter()-started, timings=timings,
                device=str(device), view=view))

    progress('running')
    if settings.get('source_host'):
        from .erp_feed import remote_records
        packets = remote_records(settings, selected)
    else:
        packets = itertools.repeat(None)
    with ThreadPoolExecutor(max_workers=2) as writer:
        for row, packet in zip(selected, packets):
            tick = time.perf_counter()
            if packet is None:
                record = raw_records[row['id']]
                from .erp_feed import load_motion_record
                raw = load_motion_record(motion_root, record)
                frame = torch.arange(0, record['frames'], 5)
                indices = frame
                scenes = None
            else:
                raw, frame = packet['raw'], packet['frame']
                indices = torch.arange(len(frame))
                scenes = {s['id']: s for s in packet['scenes']}
            if 'link_position' in raw:
                positions, rotations = _world_links(raw, motion['body_names'], indices, device)
            else:
                positions, rotations = joint_skeleton.from_raw(
                    raw['q'].index_select(0, indices).to(device),
                    raw['root_position'].index_select(0, indices).to(device),
                    raw['root_quaternion'].index_select(0, indices).to(device))
                positions = positions.index_select(1, body_indices)
                rotations = rotations.index_select(1, body_indices)
            camera_position, camera_rotation = mount(positions[:, waist], rotations[:, waist])
            timings['motion_io_and_transfer'] += time.perf_counter()-tick
            variants = []
            for variant in row.get('variants', [row]):
                source = source_erp[variant['id']]
                relative = Path('clips')/variant['id'][:2]/(variant['id']+'.pt')
                target = output/'erp'/relative
                entry = {key: copy.deepcopy(value) for key, value in source.items() if key != 'variants'}
                entry.update(cache=relative.as_posix())
                new_identity = dict(source['source_identity'], contract_sha256=identity)
                if target.exists():
                    saved = torch.load(target, map_location='cpu', weights_only=False, mmap=True)
                    if saved['source_identity'] != new_identity or not torch.equal(saved['frame'], frame):
                        raise ValueError(f'Existing capture identity differs: {target}')
                    if tensor_digest(saved) != saved['content_sha256']:
                        raise ValueError(f'Existing capture content changed: {target}')
                    entry.update(cache_sha256=digest(target), content_sha256=saved['content_sha256'])
                    counts['resumed_variants'] += 1
                else:
                    tick = time.perf_counter()
                    scene = (torch.load(cache/variant['path'], map_location='cpu', weights_only=False,
                                        mmap=True)['scene'] if scenes is None else scenes[variant['id']])
                    scanner.set_scene(scene['triangles'])
                    timings['scene_io_and_bvh'] += time.perf_counter()-tick
                    tick = time.perf_counter()
                    arrays = dict(depth=torch.empty(len(frame), 40, 40, dtype=torch.float16, device=device),
                                  valid=torch.empty(len(frame), 40, 40, dtype=torch.bool, device=device),
                                  occluded=torch.empty(len(frame), 40, 40, dtype=torch.bool, device=device))
                    for begin in range(0, len(frame), chunk):
                        end = min(begin+chunk, len(frame))
                        result = scanner.scan(camera_position[begin:end], camera_rotation[begin:end],
                                              positions[begin:end], rotations[begin:end], scene['floor'])
                        for name in arrays:
                            arrays[name][begin:end] = result[name]
                    payload = {name: value.cpu() for name, value in arrays.items()}
                    payload.update(frame=frame, camera_position=camera_position.cpu(),
                                   camera_rotation=camera_rotation.cpu(), source_identity=new_identity,
                                   urdf_sha256=original['urdf_sha256'], schema=old_erp['schema'],
                                   calibration_identity=contract['sensors'], view=view)
                    timings['render_and_copy'] += time.perf_counter()-tick
                    pending.append((writer.submit(_write_capture, target, payload), entry))
                    if len(pending) >= 4:
                        finish_one()
                variants.append(entry)
                observations[entry['id']] = entry
                counts['variants'] += 1
                counts['captures'] += len(frame)
            records.append(variants)
            counts['clips'] += 1
            progress('running')
            if counts['clips'] % 10 == 0:
                print(json.dumps(dict(**counts, elapsed_seconds=round(time.perf_counter()-started, 2))), flush=True)
        while pending:
            finish_one()
    if counts['clips'] != len(selected):
        raise EOFError('Not all selected motions were scanned')
    if settings.get('source_host'):
        next(packets, None)  # Complete the reader's exit-code check after its last yield.
    records = [dict(variants[0], variants=variants) for variants in records]
    header = dict(schema=old_erp['schema'], contract=contract, records=records, excluded=[], filtered=[],
                  coverage=dict(requested=len(selected), complete=len(selected), excluded=0))
    # Publish complete ERP first; the motion manifest is the final completion marker.
    _atomic(output/'erp/manifest.json', header)
    result = overlay_manifest(original, observations, published, digest(output/'erp/manifest.json'), view)
    _atomic(output/'manifest.json', result)
    progress('complete')
    return output/'manifest.json'


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    parser.add_argument('--limit', type=int, default=0)
    args = parser.parse_args()
    print(export(yaml.safe_load(Path(args.config).read_text()), args.limit))
