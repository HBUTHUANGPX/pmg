"""Audit backward stair ascent/descent without modifying source data or running jobs."""

import argparse
import copy
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path

import numpy as np

from .sampling import classify_motion


def _sustained_starts(mask, fps):
    starts = np.flatnonzero(mask)
    runs = np.split(starts, np.flatnonzero(np.diff(starts) != 1)+1)
    threshold = max(1, round(.4*fps))
    return runs, max((len(run) for run in runs), default=0), threshold


def classify(position, rotation, support, fps, motion_class=None):
    """Exclude sustained backward ascent or descent, retaining forward stairs."""
    if not all(np.isfinite(value).all() for value in (position, rotation, support)):
        return dict(status='review_nonfinite', backward_windows=0, ascending_windows=0,
                    descending_windows=0, exclude_backward_ascent=False,
                    exclude_backward_descent=False, motion_class=None)
    motion = classify_motion(position, support, fps, motion_class=motion_class)
    n = max(1, round(fps))
    if len(position) <= n:
        return dict(status='too_short', backward_windows=0, ascending_windows=0,
                    descending_windows=0, exclude_backward_ascent=False,
                    exclude_backward_descent=False, motion_class=motion)
    displacement = position[n:]-position[:-n]
    forward = rotation[..., :2, 0]
    forward = forward/np.maximum(np.linalg.norm(forward, axis=-1, keepdims=True), 1e-8)
    direction = forward[n:]+forward[:-n]
    direction /= np.maximum(np.linalg.norm(direction, axis=-1, keepdims=True), 1e-8)
    distance = np.linalg.norm(displacement[:, :2], axis=-1)
    along = (displacement[:, :2]*direction).sum(-1)
    cosine = along/np.maximum(distance, 1e-8)
    support_level = np.median(support, axis=-1)
    rise = displacement[:, 2]
    support_rise = support_level[n:]-support_level[:-n]
    ascending = (rise >= .08) & (support_rise >= .06) & (distance >= .10)
    backward = ascending & (cosine <= -.5) & (along <= -.08)
    descending = (rise <= -.08) & (support_rise <= -.06) & (distance >= .10)
    backward_descent = descending & (cosine <= -.5) & (along <= -.08)
    # Overlapping windows still must cover at least 0.4 seconds of starts.
    runs, longest, threshold = _sustained_starts(backward, fps)
    descent_runs, descent_longest, _ = _sustained_starts(backward_descent, fps)
    ascent_excluded = longest >= threshold
    descent_excluded = descent_longest >= threshold
    status = ('exclude_backward_ascent' if ascent_excluded else
              'exclude_backward_descent' if descent_excluded else
              'review' if backward.any() or backward_descent.any() else 'keep')
    motion = None
    if np.isfinite(position).all() and np.isfinite(support).all():
        motion = classify_motion(position, support, fps, motion_class=motion_class)
    return dict(status=status, backward_windows=int(backward.sum()),
                ascending_windows=int(ascending.sum()),
                descending_windows=int(descending.sum()),
                exclude_backward_ascent=bool(ascent_excluded),
                exclude_backward_descent=bool(descent_excluded),
                longest_backward_start_run_frames=longest,
                longest_backward_descent_start_run_frames=descent_longest,
                net_root_rise_m=float(position[-1, 2]-position[0, 2]),
                min_ascending_direction_cosine=float(cosine[ascending].min()) if ascending.any() else None,
                motion_class=motion,
                intervals=[dict(start_frame=int(run[0]), end_frame=int(run[-1]+n),
                                root_rise_m=float(position[run[-1]+n, 2]-position[run[0], 2]))
                           for run in runs if len(run) >= threshold],
                backward_descent_intervals=[
                    dict(start_frame=int(run[0]), end_frame=int(run[-1]+n),
                         root_fall_m=float(position[run[0], 2]-position[run[-1]+n, 2]))
                    for run in descent_runs if len(run) >= threshold])


def audit_record(args):
    import torch
    torch.set_num_threads(1)
    root, row, fps = args
    clip = torch.load(Path(root)/row['path'], map_location='cpu', mmap=True, weights_only=False)
    p = clip['position'][:, 0].numpy()
    r = clip['rotation'][:, 0].numpy()
    results = []
    for entry in row.get('variants', [row]):
        variant = (clip if entry['path'] == row['path'] else torch.load(
            Path(root)/entry['path'], map_location='cpu', mmap=True, weights_only=False))
        results.append(dict(id=entry['id'], **classify(
            p, r, variant['support_height'].numpy(), fps,
            motion_class=row.get('motion_class'))))
    # All variants use the same motion; any confirmed scene excludes that family.
    result = max(results, key=lambda x: (x['status'] == 'exclude_backward_ascent',
                                        x['status'] == 'exclude_backward_descent',
                                        x['status'].startswith('review'),
                                        x['backward_windows'], x['descending_windows']))
    result = {key: value for key, value in result.items() if key != 'id'}
    # Flat crouch/jump motion must not be mistaken for stairs.
    stair_source = ('/stairs/' in row['source'].lower()
                    or result['motion_class'] in ('stair_up', 'stair_down'))
    if not stair_source and result['status'] in (
            'exclude_backward_ascent', 'exclude_backward_descent'):
        result['status'] = 'review_nonstairs'
    return dict(id=row['id'], source=row['source'], split=row['split'],
                frames=row['frames'], variants=len(row.get('variants', [row])),
                stair_source=stair_source, time_reversed='time_reversed' in row['source'],
                variant_audits=results, **result)


def audit(cache, workers):
    cache = Path(cache).resolve()
    data = (cache/'manifest.json').read_bytes()
    manifest = json.loads(data)
    if manifest.get('coordinate_frame') != 'z_up':
        raise ValueError('Audit requires the Z-up cache')
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows = list(pool.map(audit_record,
                    ((str(cache), r, manifest['fps']) for r in manifest['records']), chunksize=8))
    return dict(cache=str(cache), manifest_sha256=hashlib.sha256(data).hexdigest(),
                fps=manifest['fps'], clips=len(rows),
                counts=dict(Counter(r['status'] for r in rows)),
                motion_classes=dict(Counter(r['motion_class'] for r in rows)),
                split_counts=dict(Counter(r['split'] for r in rows)),
                stair_clips=sum(r['stair_source'] for r in rows),
                scene_variants=sum(r['variants'] for r in rows), records=rows,
                policy='1s displacement: root rise>=8cm, median support rise>=6cm, '
                       'horizontal distance>=10cm, heading cosine<=-0.5, '
                       'backward displacement>=8cm, for ascent or descent; '
                       '>=0.4s contiguous window starts; '
                       'exclude only stair-source motions; all other candidates require review')


def filtered_manifest(manifest, cache, report):
    """Independent selection index; all surviving payloads/ERP remain in place."""
    excluded_status = {'exclude_backward_ascent', 'exclude_backward_descent'}
    excluded = {r['id'] for r in report['records'] if r['status'] in excluded_status}
    result = copy.deepcopy(manifest)
    result['records'] = [r for r in result['records'] if r['id'] not in excluded]
    annotations = {r['id']: r for r in report['records']}
    for row in result['records']:
        row['motion_class'] = annotations.get(row['id'], {}).get('motion_class', row.get('motion_class'))
        # The loader accepts absolute payload paths. No motion or ERP is rebuilt.
        original = row['path']
        for entry in row.get('variants', []):
            entry['path'] = str(Path(cache)/entry['path'])
        row['path'] = str(Path(cache)/original)
    result['selection'] = dict(source_cache=str(cache), source_manifest_sha256=report['manifest_sha256'],
                               policy=report['policy'], excluded_ids=sorted(excluded),
                               retained_clips=len(result['records']), excluded_clips=len(excluded))
    result['selection']['previous_selection'] = manifest.get('selection')
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('cache')
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    print(json.dumps(audit(args.cache, args.workers), ensure_ascii=False))
