"""Clip-balanced Tokenizer ablation diagnostics on fixed windows."""

import argparse
import json
from pathlib import Path

import torch

from md_pmg.data import features, sha256
from md_pmg.evaluation import load_model
from md_pmg.features import root_conditions, rotation_6d_to_matrix, ROTATION
from md_pmg.joint_motion import decode_joints
from md_pmg.local_motion import canonicalize, encoder_body, relative_geometry
from md_pmg.skeleton import Skeleton


def angle(a, b):
    relative = a.transpose(-1, -2)@b
    cosine = ((relative.diagonal(dim1=-2, dim2=-1).sum(-1)-1)/2).clamp(-1, 1)
    return cosine.acos()


def contact_metrics(predicted, truth, mask=None):
    if mask is None:
        mask = torch.ones_like(truth, dtype=torch.bool)
    p, t = predicted > .5, truth > .5
    tp = (p & t & mask).sum().float()
    pp, tt = (p & mask).sum(), (t & mask).sum()
    return dict(count=mask.sum(), precision=tp/pp.clamp_min(1), recall=tp/tt.clamp_min(1),
                f1=2*tp/(pp+tt).clamp_min(1))


@torch.no_grad()
def measure(model, stats, skeleton, sample):
    config = model.config
    root, body = features(sample, config)
    valid = torch.ones(body.shape[:2], dtype=torch.bool, device=body.device)
    condition = stats.condition.normalize(root_conditions(root, config.fps, local=True))
    decoded, _, latent = model(encoder_body(body, sample['q'], stats), condition, valid)
    motion = decode_joints(decoded, root, stats, skeleton)
    rp, rt = motion.rotation[..., 0, :, :], sample['rotation'][..., 0, :, :]
    rotation_error = angle(rp, rt)
    dp = rp[:, :-1].transpose(-1, -2)@rp[:, 1:]
    dt = rt[:, :-1].transpose(-1, -2)@rt[:, 1:]
    identity = torch.eye(3, device=rp.device)
    qp = torch.diff(motion.joint_pos, dim=1)*config.fps
    qt = torch.diff(sample['q'], dim=1)*config.fps
    lp, lr = relative_geometry(motion.position, motion.rotation)
    tp, tr = relative_geometry(sample['position'], sample['rotation'])
    probability, target = motion.body[..., -4:], body[..., -4:]
    transition = torch.zeros_like(target, dtype=torch.bool)
    edges = target[:, 1:] != target[:, :-1]
    transition[:, 1:] |= edges
    transition[:, :-1] |= edges
    contacts = contact_metrics(probability, target)
    result = dict(
        q_mae_rad=(motion.joint_pos-sample['q']).abs().mean(),
        root_rotation_mean_rad=rotation_error.mean(),
        root_rotation_p90_rad=rotation_error.quantile(.9),
        root_rotation_increment_error_rad_s=angle(dp, dt).mean()*config.fps,
        root_rotation_speed_pred_rms_rad_s=(angle(identity, dp)*config.fps).square().mean().sqrt(),
        root_rotation_speed_gt_rms_rad_s=(angle(identity, dt)*config.fps).square().mean().sqrt(),
        joint_velocity_mae_rad_s=(qp-qt).abs().mean(),
        joint_speed_pred_rms_rad_s=qp.square().mean().sqrt(),
        joint_speed_gt_rms_rad_s=qt.square().mean().sqrt(),
        patch_boundary_velocity_error_rad_s=(qp[:, 3::4]-qt[:, 3::4]).abs().mean(),
        root_relative_fk_mpjpe_m=(lp[..., 1:28, :]-tp[..., 1:28, :]).norm(dim=-1).mean(),
        fixed_reference_fk_mpjpe_m=(motion.position[..., 1:28, :]-sample['position'][..., 1:28, :]).norm(dim=-1).mean(),
        root_relative_fk_rotation_rad=angle(lr[..., 1:28, :, :], tr[..., 1:28, :, :]).mean(),
        fixed_reference_fk_rotation_rad=angle(motion.rotation[..., 1:28, :, :], sample['rotation'][..., 1:28, :, :]).mean(),
        contact_mse=(probability-target).square().mean(),
        contact_brier=(probability.clamp(0, 1)-target).square().mean(),
        contact_score_outside_01=((probability < 0) | (probability > 1)).float().mean(),
        latent_saturated_scalar_fraction=((latent <= -1) | (latent >= 31/32)).float().mean(),
        latent_temporal_variance=latent.var(dim=1, unbiased=False).mean(),
    )
    for prefix, values in [('contact', contacts),
                           ('contact_transition', contact_metrics(probability, target, transition)),
                           ('contact_steady', contact_metrics(probability, target, ~transition))]:
        result.update({f'{prefix}_{k}': v for k, v in values.items()})
    for i, name in enumerate(('left_heel', 'left_toe', 'right_heel', 'right_toe')):
        result.update({f'{name}_{k}': v for k, v in contact_metrics(probability[..., i], target[..., i]).items()})
    contact = target > .5
    gate = contact[:, 1:] & contact[:, :-1]
    gate &= sample['support_id'][:, 1:] == sample['support_id'][:, :-1]
    gate &= sample['support_id'][:, 1:] >= 0
    for name, points in [('pred', motion.position), ('gt', sample['position'])]:
        speed = torch.diff(points[..., 28:, :], dim=1).norm(dim=-1)*config.fps
        result[f'contact_slip_{name}_m_s'] = (speed*gate).sum()/gate.sum().clamp_min(1)
    return {key: float(value) for key, value in result.items()}


def summary(rows):
    # Each clip contributes equally, regardless of duration or repeated windows.
    keys = rows[0]['metrics'].keys()
    return {k: sum(row['metrics'][k] for row in rows)/len(rows) for k in keys}


def stair_family(record):
    name = Path(record['source']).stem
    return name.split('from_motion_', 1)[1].split('__', 1)[0] if 'from_motion_' in name else None


def window_starts(frames, length):
    if frames < length:
        raise ValueError(f'Clip has {frames} frames; requested {length}')
    return sorted({0, frames-length})


def source_group(record):
    path = record['source'].lower()
    if '/stairs/' in path:
        return 'stairs'
    if '/mdrt/amass/' in path or '/mdrt/bones-seed/' in path:
        return 'non_stairs_source'
    return 'unknown'


@torch.no_grad()
def evaluate(cache, checkpoints, skeleton, device):
    manifest = json.loads((cache/'manifest.json').read_text())
    if (manifest.get('schema') != 'md_pmg.positions.v3'
            or manifest.get('coordinate_frame') != 'z_up'
            or manifest.get('fps') != 25 or manifest.get('urdf_sha256') != sha256(skeleton.urdf)):
        raise ValueError('Evaluation requires matching Z-up/v3/25Hz cache and URDF')
    selected = [r for r in manifest['records'] if r['split'] == 'validation']
    result = {}
    models = {}
    for name, path in checkpoints.items():
        model, stats, _, saved = load_model(path, device)
        if saved['urdf_sha256'] != manifest['urdf_sha256'] or saved['stage'] != 'tokenizer':
            raise ValueError('Checkpoint skeleton/stage differs from this Tokenizer evaluation')
        models[name] = model, stats
    for model, _ in models.values():
        if not model.config.local or model.config.latent_dim != 64 or model.config.levels != 64:
            raise ValueError('This diagnostic is for joint_local_v2 64x64 Tokenizers only')
    rows = {name: [] for name in models}
    windows = []
    for record in selected:
        clip = torch.load(cache/record['path'], map_location='cpu', weights_only=False, mmap=True)
        per_arm = {name: [] for name in models}
        for length in (28, 52, 80, 124):
            for start in window_starts(record['frames'], length):
                sample = {key: clip[key][start:start+length][None].to(device)
                          for key in ('q', 'position', 'rotation', 'support_height', 'support_id')}
                sample = canonicalize(sample)
                windows.append(dict(id=record['id'], start=start, length=length))
                for name, (model, stats) in models.items():
                    per_arm[name].append(measure(model, stats, skeleton, sample))
        for name in models:
            measurements = per_arm[name]
            rows[name].append(dict(id=record['id'], source_sha256=record['source_sha256'],
                                   terrain=source_group(record),
                                   metrics={k: sum(m[k] for m in measurements)/len(measurements) for k in measurements[0]}))
    for name, records in rows.items():
        result[name] = dict(overall=summary(records), clips=records,
                           by_terrain={terrain: summary([r for r in records if r['terrain'] == terrain])
                                       for terrain in sorted({r['terrain'] for r in records})})
    return dict(cache_manifest_sha256=sha256(cache/'manifest.json'), windows=windows, arms=result)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--cache', required=True)
    parser.add_argument('--holdout', required=True)
    parser.add_argument('--results', required=True)
    parser.add_argument('--urdf', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    device = torch.device('cuda')
    cache, holdout = Path(args.cache), Path(args.holdout)
    a = json.loads((cache/'manifest.json').read_text())
    b = json.loads((holdout/'manifest.json').read_text())
    hashes_a, hashes_b = ({r['source_sha256'] for r in m['records']} for m in (a, b))
    if hashes_a & hashes_b:
        raise ValueError('Holdout overlaps training/selection sources')
    families_a, families_b = ({stair_family(r) for r in m['records']} - {None} for m in (a, b))
    checkpoints = {p.parent.name: p for p in sorted(Path(args.results).glob('*/tokenizer.pt'))}
    if not checkpoints:
        raise ValueError('No completed Tokenizer checkpoints found')
    for path in checkpoints.values():
        metadata = torch.load(path, map_location='cpu', weights_only=False)
        if metadata['cache_manifest_sha256'] != sha256(cache/'manifest.json'):
            raise ValueError('Checkpoint training-cache provenance mismatch')
    skeleton = Skeleton(args.urdf).to(device)
    report = dict(unit='equal weight per clip; two boundary windows per length, duplicates removed',
                  terrain_label='source collection group, not geometric classification; unknown sources remain unknown',
                  split_limitation='source hashes disjoint; motion-family independence not established',
                  overlapping_stair_families=sorted(families_a & families_b),
                  scope='Tokenizer conditional reconstruction, not Root/Body generation or replanning',
                  contact_transition='either endpoint of a change in the same foot GT contact',
                  patch_boundary='velocity error at 4-frame patch boundaries; not online replanning',
                  checkpoint_sha256={name: sha256(path) for name, path in checkpoints.items()},
                  selection=evaluate(cache, checkpoints, skeleton, device),
                  holdout=evaluate(holdout, checkpoints, skeleton, device))
    Path(args.output).write_text(json.dumps(report, indent=2))
    print(json.dumps({name: group['overall'] for name, group in report['holdout']['arms'].items()}, indent=2))


if __name__ == '__main__':
    main()
