"""Export fixed Root predictions with matching Z-up terrain and reference joints."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation
import torch

from .config import ModelConfig
from .data import features
from .local_motion import canonicalize, heading_matrix
from .skeleton import JOINT_NAMES


def display_paths(history, target, raw, actual, height_offset):
    result = {}
    for name, value in (('history', history), ('target', target), ('raw', raw), ('actual', actual)):
        array = value.detach().cpu().numpy().copy()
        array[..., 2] += height_offset
        result[name] = array
    return result


def export_root(evaluation, cache, output, indices):
    evaluation, cache, output = Path(evaluation), Path(cache), Path(output)
    report = json.loads((evaluation/'report.json').read_text())
    paths = torch.load(evaluation/'paths.pt', map_location='cpu', weights_only=False)
    manifest = json.loads((cache/'manifest.json').read_text())
    if manifest.get('coordinate_frame') != 'z_up':
        raise ValueError('Root viewer export requires the migrated Z-up cache')
    records = {row['id']: row for row in manifest['records']}
    output.mkdir(parents=True, exist_ok=True)
    h, g = report['history_frames'], report['generation_frames']
    config = ModelConfig(decoder_representation='joint_local_v2')
    cases, counts = [], {'flat': 0, 'stair': 0}
    for index in indices:
        info = report['per_case'][index]
        clip = torch.load(cache/records[info['clip_id']]['path'], map_location='cpu', weights_only=False)
        start = info['start_frame']
        sample = {key: clip[key][start:start+h+g][None]
                  for key in ('q', 'position', 'rotation', 'support_height', 'support_id')}
        sample = canonicalize(sample)
        reference, _ = features(sample, config)
        torch.testing.assert_close(reference[0, h:], paths['target'][index], atol=2e-5, rtol=1e-5)
        offset = float(sample['origin'][0, 2])-float(clip['scene']['floor'])
        arrays = display_paths(paths['history'][index], paths['target'][index], paths['raw'][index],
                               paths['actual'][index], offset)
        triangles = clip['scene']['triangles'] @ sample['yaw'][0].T-sample['origin'][0]
        triangles[..., 2] += offset
        arrays['terrain_triangles'] = triangles.numpy()
        arrays['known'] = paths['known'][index, :, :5].all(-1).numpy()
        arrays['q'] = sample['q'][0, h:].numpy()
        rotation = sample['rotation'][0, h:, 0]
        target = paths['target'][index]
        actual = paths['actual'][index]
        turn = heading_matrix(torch.atan2(actual[:, 4], actual[:, 3])-
                              torch.atan2(target[:, 4], target[:, 3]))
        quat = Rotation.from_matrix((turn @ rotation).numpy()).as_quat()
        arrays['auxiliary_wxyz'] = quat[:, [3, 0, 1, 2]].astype(np.float32)
        kind = info['terrain']
        rise = float(target[-1, 2]-target[0, 2])
        if kind == 'stair' and rise <= .08:
            raise ValueError(f'Selected stair window is not ascending: {info["clip_id"]}')
        counts[kind] += 1
        name = f'{info["clip_id"]}.npz'
        np.savez_compressed(output/name, **arrays)
        label = ('平地' if kind == 'flat' else '上楼梯')+f' {counts[kind]} · '+Path(info['source']).stem
        cases.append(dict(id=info['clip_id'], label=label, terrain=kind, file=name,
                          source=info['source'], start_frame=start, rise_m=rise,
                          metrics=info['metrics']))
    index = dict(step=report['step'], fps=report['fps'], history_frames=h, generation_frames=g,
                 start_anchor=report.get('start_anchor', 'legacy_first_and_last'),
                 training_contract=report.get('training_contract'),
                 checkpoint=report['checkpoint'], joint_names=JOINT_NAMES, cases=cases,
                 robot_role='reference joints attached to actual Root; no Body generation')
    (output/'index.json').write_text(json.dumps(index, ensure_ascii=False, indent=2))
    return index


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('evaluation', 'cache', 'output'):
        parser.add_argument('--'+key, required=True)
    parser.add_argument('--indices', type=int, nargs='+', required=True)
    args = parser.parse_args()
    result = export_root(**vars(args))
    print(f'Exported {len(result["cases"])} fixed Root cases at step {result["step"]}')
