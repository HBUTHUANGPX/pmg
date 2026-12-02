"""CPU-only NAS reader; stream capture poses and existing triangles to a GPU host."""

import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import io
import json
from pathlib import Path
import shlex
import struct
import subprocess
import sys

import torch
import numpy as np


def load_motion_record(motion_root, record):
    """Read a legacy FK tensor cache or an explicitly labelled PBFM reference."""
    path = Path(motion_root) / record['cache']
    if record.get('source_format') != 'pbfm_reference_npz':
        return torch.load(path, map_location='cpu', weights_only=False, mmap=True)
    from .skeleton import JOINT_NAMES
    with np.load(path, allow_pickle=False) as source:
        names = source['joint_names'].astype(str).tolist()
        order = np.asarray([names.index(name) for name in JOINT_NAMES])
        quaternion = source['root_quat_xyzw']
        return dict(q=torch.from_numpy(np.take(source['joint_pos'], order, axis=1).copy()).float(),
                    root_position=torch.from_numpy(source['root_pos_w'].copy()).float(),
                    root_quaternion=torch.from_numpy(np.concatenate((quaternion[:, 3:], quaternion[:, :3]), -1)).float())


def pack_record(cache, motion_root, raw_record, row):
    raw = load_motion_record(motion_root, raw_record)
    frame = torch.arange(0, raw_record['frames'], 5)
    keys = (('q', 'root_position', 'root_quaternion') if 'link_position' not in raw
            else ('root_position', 'root_quaternion', 'link_position', 'link_rotation'))
    captured = {key: raw[key].index_select(0, frame) for key in keys}
    scenes = []
    for variant in row.get('variants', [row]):
        payload = torch.load(Path(cache)/variant['path'], map_location='cpu', weights_only=False, mmap=True)
        scenes.append(dict(id=variant['id'], triangles=payload['scene']['triangles'].clone(),
                           floor=payload['scene']['floor']))
    return dict(id=row['id'], frame=frame, raw=captured, scenes=scenes)


def read_packet(stream):
    header = stream.read(8)
    if len(header) != 8:
        raise EOFError('ERP input stream ended before a capture packet')
    size = struct.unpack('<Q', header)[0]
    payload = stream.read(size)
    if len(payload) != size:
        raise EOFError('ERP input stream contains a truncated capture packet')
    return torch.load(io.BytesIO(payload), weights_only=False, map_location='cpu')


def remote_records(settings, rows):
    command = shlex.join(['env', 'OMP_NUM_THREADS=1', 'OPENBLAS_NUM_THREADS=1',
                         'PYTHONDONTWRITEBYTECODE=1', 'PYTHONPATH='+settings['source_code'],
                         settings['source_python'], '-u', '-m', 'md_pmg.erp_feed',
                         '--cache', settings['source_cache']])
    process = subprocess.Popen(['ssh', '-o', 'BatchMode=yes', settings['source_host'], command],
                               stdin=subprocess.PIPE, stdout=subprocess.PIPE)
    try:
        process.stdin.write(json.dumps([r['id'] for r in rows]).encode())
        process.stdin.close()
        for row in rows:
            packet = read_packet(process.stdout)
            if packet['id'] != row['id']:
                raise ValueError('ERP capture stream changed selected motion order')
            yield packet
        if process.wait() != 0:
            raise RuntimeError('ERP NAS reader failed')
    finally:
        process.stdout.close()
        if process.poll() is None:
            process.terminate()
            process.wait()


def feed(cache, identifiers):
    torch.set_num_threads(1)
    cache = Path(cache)
    manifest = json.loads((cache/'manifest.json').read_text())
    rows = {r['id']: r for r in manifest['records']}
    motion_manifest = Path(manifest['motion_manifest'])
    motion = json.loads(motion_manifest.read_text())
    raw_records = {r['id']: r for split in ('train', 'validation') for r in motion[split]}
    with ThreadPoolExecutor(max_workers=2) as pool:
        pending = deque()
        index = iter(identifiers)

        def enqueue():
            clip = next(index, None)
            if clip is None:
                return False
            pending.append(pool.submit(pack_record, cache, motion_manifest.parent, raw_records[clip], rows[clip]))
            return True

        for _ in range(3):
            enqueue()
        while pending:
            packet = pending.popleft().result()
            buffer = io.BytesIO()
            torch.save(packet, buffer)
            data = buffer.getbuffer()
            sys.stdout.buffer.write(struct.pack('<Q', len(data)))
            sys.stdout.buffer.write(data)
            sys.stdout.buffer.flush()
            enqueue()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache', required=True)
    args = parser.parse_args()
    feed(args.cache, json.load(sys.stdin))
