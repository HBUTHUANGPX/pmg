"""Read-only real-cache migration conservation check, independent of training."""

import argparse
import json
from pathlib import Path

import torch

from md_pmg.data import sha256
from md_pmg.features import build_features, forward_difference
from md_pmg.geometry import support_query
from md_pmg.skeleton import Skeleton


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--source', required=True)
    parser.add_argument('--migrated', required=True)
    parser.add_argument('--urdf', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    old_dir, new_dir = Path(args.source), Path(args.migrated)
    manifest = json.loads((new_dir/'manifest.json').read_text())
    skeleton = Skeleton(args.urdf)
    payloads = 0
    frames = 0
    max_fk_p = max_fk_r = 0.
    for row in manifest['records']:
        base = torch.load(new_dir/row['path'], weights_only=False, map_location='cpu', mmap=True)
        for entry in row.get('variants', [row]):
            old = torch.load(old_dir/entry['path'], weights_only=False, map_location='cpu', mmap=True)
            new = torch.load(new_dir/entry['path'], weights_only=False, map_location='cpu', mmap=True)
            assert sha256(old_dir/entry['path']) == entry['source_cache_sha256']
            assert sha256(new_dir/entry['path']) == entry['cache_sha256']
            for key in ('q', 'support_height', 'support_id', 'observation_index', 'depth', 'valid'):
                if key in old:
                    assert torch.equal(old[key], new[key]), (entry['path'], key)
            if 'position' in new:
                p, r = skeleton(new['q'], new['position'][:, 0], new['rotation'][:, 0])
                max_fk_p = max(max_fk_p, float((p-new['position']).abs().max()))
                max_fk_r = max(max_fk_r, float((r-new['rotation']).abs().max()))
                speed = forward_difference(old['position'][None, :, 28:], 25).norm(dim=-1)
                old_contact = ((old['position'][None, :, 28:, 1]-old['support_height'][None]).abs() < .03)
                old_contact &= (speed < .05) & (old['support_id'][None] >= 0)
                _, body = build_features(new['position'][None], new['rotation'][None], new['support_height'][None], new['support_id'][None], link_velocity=False)
                assert torch.equal(old_contact, body[..., -4:].bool())
                frames += len(new['q'])
            points = base['position'][::max(1, len(base['q'])//4), 28:]
            if 'triangles' in new['scene']:
                height, owner = support_query(points, new['scene'])
                selected = slice(None, None, max(1, len(base['q'])//4))
                torch.testing.assert_close(height, new['support_height'][selected], atol=2e-5, rtol=1e-5)
                assert torch.equal(owner, new['support_id'][selected])
            payloads += 1
    assert max_fk_p < 1e-5 and max_fk_r < 1e-5
    report = dict(status='passed', clips=len(manifest['records']), payloads=payloads,
                  frames=frames, fk_max_position_error_m=max_fk_p, fk_max_matrix_error=max_fk_r,
                  contacts='all base-clip frame labels identical',
                  source='all original payload hashes unchanged',
                  erp='all embedded depth/mask/index tensors identical',
                  geometry='sampled original support height and support IDs match all scenes')
    Path(args.output).write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
