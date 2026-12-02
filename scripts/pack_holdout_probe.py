"""Stream eight disjoint held-out motion clips; source cache is read-only."""

import argparse
import copy
import hashlib
import io
import json
from pathlib import Path
import random
import sys
import tarfile

import torch


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--cache', required=True)
    parser.add_argument('--exclude-hashes', required=True)
    args = parser.parse_args()
    cache = Path(args.cache)
    manifest = json.loads((cache/'manifest.json').read_text())
    excluded = set(args.exclude_hashes.split(','))
    selected = []
    rng = random.Random(20261022)
    for stairs in (False, True):
        rows = [r for r in manifest['records'] if r['split'] == 'validation'
                and 128 <= r['frames'] <= 800
                and ('stairs' in r['source'].lower()) == stairs]
        rng.shuffle(rows)
        group = []
        for row in rows:
            if row['source_sha256'] not in excluded:
                group.append(copy.deepcopy(row))
                excluded.add(row['source_sha256'])
            if len(group) == 4:
                break
        if len(group) != 4:
            raise ValueError(f'Need four source-hash-disjoint held-out clips: stairs={stairs}')
        selected.extend(group)
    # Tokenizer-only heldout: preserve original base scene and cached support.
    # ERP is not needed and no data/geometry is recomputed.
    with tarfile.open(fileobj=sys.stdout.buffer, mode='w|gz') as archive:
        for row in selected:
            clip = torch.load(cache/row['path'], weights_only=False, map_location='cpu')
            if 'erp_cache' in clip:
                clip['erp_cache'] = str((cache/clip['erp_cache']).resolve())
            buffer = io.BytesIO()
            torch.save(clip, buffer)
            payload = buffer.getvalue()
            row.pop('variants', None)
            row['cache_sha256'] = hashlib.sha256(payload).hexdigest()
            member = tarfile.TarInfo(row['path'])
            member.size = len(payload)
            archive.addfile(member, io.BytesIO(payload))
        manifest['records'] = selected
        manifest['subset_role'] = 'source_hash_disjoint_holdout_family_independence_unverified'
        payload = json.dumps(manifest, indent=2).encode()
        member = tarfile.TarInfo('manifest.json')
        member.size = len(payload)
        archive.addfile(member, io.BytesIO(payload))


if __name__ == '__main__':
    main()
