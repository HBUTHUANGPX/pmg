"""Offline Y-up cache migration. Runtime only accepts Z-up positions.v3."""

import argparse
import copy
import json
from pathlib import Path

import torch
from tqdm import tqdm

from .data import sha256


def _points(value):
    return torch.stack((value[..., 0], -value[..., 2], value[..., 1]), -1)


def _payload(value, source):
    result = dict(value)
    result['coordinate_frame'] = 'z_up'
    if 'position' in value:
        result['position'] = _points(value['position'])
        r = value['rotation']
        # Left multiplication only: URDF local axes never changed.
        result['rotation'] = torch.stack((r[..., 0, :], -r[..., 2, :], r[..., 1, :]), -2)
    if 'scene' in value:
        scene = dict(value['scene'])
        if 'triangles' in scene:
            scene['triangles'] = _points(scene['triangles'])
        scene['planes'] = [torch.cat((_points(p[..., :3]), p[..., 3:]), -1)
                           for p in scene['planes']]
        scene['coordinate_frame'] = 'z_up'
        result['scene'] = scene
    if 'erp_cache' in value:
        result['erp_cache'] = str((source/value['erp_cache']).resolve())
    return result


def migrate_cache(source, output):
    source, output = Path(source).resolve(), Path(output).resolve()
    if output == source or source in output.parents:
        raise ValueError('Use an independent output directory')
    manifest = json.loads((source/'manifest.json').read_text())
    if (manifest.get('schema') not in ('md_pmg.positions.v1', 'md_pmg.positions.v2')
            or manifest.get('coordinate_frame', 'y_up') != 'y_up'):
        raise ValueError('Source must be an unmigrated positions.v1/v2 Y-up cache')
    output.mkdir(parents=True, exist_ok=False)
    result = copy.deepcopy(manifest)
    converted = {}
    external = set()
    for row in tqdm(result['records'], desc='Migrate Z-up', unit='clip'):
        entries = row.get('variants', [row])
        for entry in entries:
            relative = Path(entry['path'])
            if relative.is_absolute() or '..' in relative.parts:
                raise ValueError(f'Cache payload must stay inside its directory: {relative}')
            if str(relative) not in converted:
                original_hash = sha256(source/relative)
                if entry.get('cache_sha256', original_hash) != original_hash:
                    raise ValueError(f'Source cache hash mismatch: {relative}')
                payload = torch.load(source/relative, map_location='cpu', weights_only=False, mmap=True)
                changed = _payload(payload, source)
                if 'erp_cache' in changed:
                    external.add(changed['erp_cache'])
                destination = output/relative
                destination.parent.mkdir(parents=True, exist_ok=True)
                torch.save(changed, destination)
                converted[str(relative)] = dict(cache_sha256=sha256(destination),
                                               source_cache_sha256=original_hash,
                                               bytes=destination.stat().st_size)
            entry.update(converted[str(relative)])
        row.update(converted[row['path']])
    for key in ('motion_manifest', 'erp_manifest', 'urdf'):
        if key in result:
            result[key] = str((source/result[key]).resolve())
    report = dict(source=str(source), source_schema=manifest['schema'],
                  source_manifest_sha256=sha256(source/'manifest.json'),
                  implementation_sha256=sha256(__file__), clips=len(result['records']),
                  payloads=len(converted), coordinate_frame='z_up',
                  position_transform='(x,y,z) -> (x,-z,y)',
                  rotation_transform='left multiply inverse basis; no conjugation',
                  preserved=['q', 'support_height', 'support_id', 'observation_index', 'depth', 'valid'],
                  external_erp_references=sorted(external),
                  erp_policy='References preserved; pixels are not loaded, modified, or rescanned')
    result.update(schema='md_pmg.positions.v3', coordinate_frame='z_up', migration=report)
    # Manifest is the completion marker; failed migrations retain inspectable payloads.
    temporary = output/'manifest.json.tmp'
    temporary.write_text(json.dumps(result, indent=2))
    temporary.replace(output/'manifest.json')
    (output/'migration.json').write_text(json.dumps(report, indent=2))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source')
    parser.add_argument('output')
    args = parser.parse_args()
    print(json.dumps(migrate_cache(args.source, args.output), indent=2))


if __name__ == '__main__':
    main()
