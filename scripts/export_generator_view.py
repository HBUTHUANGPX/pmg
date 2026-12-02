"""Export evaluated Root/Body motions using the checkpoint's matching runtime."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation
import torch
from tqdm import tqdm

from md_pmg.config import ModelConfig
from md_pmg.data import features
from md_pmg.features import horizontal_position, rotation_6d_to_matrix, ROTATION
from md_pmg.local_motion import canonicalize, heading_matrix, remove_heading
from md_pmg.skeleton import Skeleton, JOINT_NAMES


def quaternion(matrix):
    shape = matrix.shape[:-2]
    value = Rotation.from_matrix(matrix.numpy().reshape(-1, 3, 3)).as_quat()
    return value[:, [3, 0, 1, 2]].reshape(*shape, 4).astype(np.float32)


def geometry(root, body):
    p = body[..., :93].reshape(*body.shape[:2], 31, 3)
    p = torch.cat((root[..., None, :3], p+horizontal_position(root[..., :3])[..., None, :]), -2)
    r = rotation_6d_to_matrix(body[..., ROTATION].reshape(*body.shape[:2], 32, 6))
    return p, r


def local_sample(clip, start, history, length, config):
    sample = {k: clip[k][start:start+length][None].clone()
              for k in ('position', 'rotation', 'q', 'support_height', 'support_id')}
    origin = horizontal_position(sample['position'][:, history-1, 0])
    sample['position'] -= origin[:, None, None]
    sample.update(origin=origin, yaw=torch.eye(3)[None])
    return canonicalize(sample) if config.local else sample


@torch.no_grad()
def export(evaluation, cache, urdf, output):
    evaluation, cache, output = Path(evaluation), Path(cache), Path(output)
    report = json.loads((evaluation/'report.json').read_text())
    saved = torch.load(evaluation/'motion.pt', map_location='cpu', weights_only=False)
    config = ModelConfig.from_dict(report['model'])
    start_anchor = report.get('start_anchor', 'legacy_first_and_last')
    root_input_contract = (
        'GT history anchor (last 4 measured frames); legacy first 4 and final '
        '4 future Root frames including height; ERP at history end'
        if start_anchor == 'legacy_first_and_last' else
        'GT history anchor (last 4 measured frames); final 4 future Root goal '
        'frames including height; no first-4 future truth; ERP at history end'
    )
    skeleton = Skeleton(urdf)
    manifest = json.loads((cache/'manifest.json').read_text())
    records = {r['id']: r for r in manifest['records']}
    output.mkdir(parents=True, exist_ok=True)
    cases = []
    for i, info in enumerate(tqdm(report['sampling'], desc='Export Root/Body replay')):
        row = records[info['clip_id']]
        clip = torch.load(cache/row['path'], map_location='cpu', weights_only=False, mmap=True)
        start = info['start_frame']
        h = info['generation_start_frame']-start
        g = info['generation_end_frame_exclusive']-info['generation_start_frame']
        n = h+g
        sample = local_sample(clip, start, h, n, config)
        target_root, _ = features(sample, config)
        reference = saved['targets']['predicted_root'][0][i:i+1]
        torch.testing.assert_close(target_root[:, h:], reference, atol=2e-5, rtol=1e-5)
        triangles = clip['scene']['triangles'] @ sample['yaw'][0].T-sample['origin'][0]
        triangles, _ = skeleton.to_robot(triangles, torch.eye(3))
        vertical = 1-horizontal_position(torch.ones(3))
        floor = float(clip['scene']['floor'])*vertical
        floor = floor @ sample['yaw'][0].T-sample['origin'][0]
        floor, _ = skeleton.to_robot(floor, torch.eye(3))
        shift = torch.tensor([0., 0., -float(floor[2])])
        triangles += shift
        gt_p, gt_r = skeleton.to_robot(sample['position'][0, :, :28], sample['rotation'][0, :, :28])
        gt_p = gt_p + shift
        capture = int(clip['observation_index'][start+h-1, 1])
        variant = row.get('variants', [row])[0]
        erp_path = variant.get('erp_cache', clip.get('erp_cache'))
        erp = torch.load(erp_path, weights_only=False, map_location='cpu', mmap=True) if erp_path else clip
        depth = erp['depth'][capture].float().numpy() if capture >= 0 else np.zeros((40, 40), np.float32)
        erp_valid = erp['valid'][capture].numpy() if capture >= 0 else np.zeros((40, 40), bool)
        erp_valid = erp_valid & np.isfinite(depth) & (depth > 0)
        depth = np.where(erp_valid, np.clip(depth, 0, 8), 0).astype(np.float32)
        for mode, stage, label in (
                ('predicted_root', 'root', 'Root轨迹'),
                ('true_root', 'pose', 'Body使用真实Root'),
                ('predicted_root', 'pipeline', '模型Root＋Body')):
            root, body, _ = saved['predictions'][mode]
            root = root[i:i+1]
            q = saved['joint_predictions'][mode][i]
            p, r = geometry(root, body[i:i+1])
            if stage == 'root':
                # Optional auxiliary body: GT joints/tilt placed on the Root branch.
                angle = torch.atan2(root[..., 4], root[..., 3])
                target_r = sample['rotation'][:, h:]
                rr = heading_matrix(angle) @ remove_heading(target_r[..., 0, :, :])
                delta = rr @ target_r[..., 0, :, :].transpose(-1, -2)
                p = (delta[..., None, :, :] @ (sample['position'][:, h:]-reference[..., None, :3])[..., None]).squeeze(-1)+root[..., None, :3]
                r = delta[..., None, :, :] @ target_r
                q = sample['q'][0, h:]
            p = torch.cat((sample['position'][:, :h], p), 1)[0, :, :28]
            r = torch.cat((sample['rotation'][:, :h], r), 1)[0, :, :28]
            p, r = skeleton.to_robot(p, r)
            p = p + shift
            q = torch.cat((sample['q'][0, :h], q), 0)
            root_condition = target_root[0].clone()
            root_condition[:, :3] = gt_p[:, 0]
            mask = np.zeros((n, 5), bool)
            mask[:h] = mask[-4:] = True
            if start_anchor == 'legacy_first_and_last':
                mask[h:h+4] = True
            if stage == 'pose':
                mask[:] = True
            error = (p-gt_p).norm(dim=-1).mean(-1).numpy()*1000
            q_error = (q-sample['q'][0]).abs().mean(-1).numpy()
            arrays = dict(gt_q=sample['q'][0].numpy(), pred_q=q.numpy(),
                          gt_root_pos=gt_p[:, 0].numpy(), pred_root_pos=p[:, 0].numpy(),
                          gt_root_quat=quaternion(gt_r[:, 0]), pred_root_quat=quaternion(r[:, 0]),
                          gt_body_pos=gt_p.numpy(), pred_body_pos=p.numpy(),
                          gt_body_quat=quaternion(gt_r), pred_body_quat=quaternion(r),
                          condition_root=root_condition.numpy(), condition_root_mask=mask,
                          condition_pose=np.zeros((n, 33), np.float32),
                          condition_pose_mask=np.zeros((n, 33), bool),
                          condition_links=np.zeros((n, 2, 4, 9), np.float32),
                          condition_link_mask=np.zeros((n, 2, 4, 9), bool),
                          metric_link_mpjpe_mm=error, metric_joint_mae_rad=q_error,
                          terrain_triangles=triangles.numpy(), erp_depth=depth, erp_valid=erp_valid)
            for name, value in arrays.items():
                if not np.isfinite(value).all():
                    raise ValueError(f'Nonfinite exported array: {info["clip_id"]} {name}')
            filename = f'{i:03d}-{stage}-{report["ddim_steps"]}step.npz'
            np.savez_compressed(output/filename, **arrays)
            metrics = dict(report['per_case'][i]['metrics'][mode])
            if stage == 'root':
                metrics = {k: v for k, v in metrics.items() if k.startswith(('root_', 'reference_root_'))}
            scenario = (f'{label}（单次预测，身体为真值辅助）' if stage == 'root'
                        else f'{label}｜{report["ddim_steps"]}步去噪')
            cases.append(dict(id=f'{info["clip_id"]}/{stage}/{report["ddim_steps"]}step', stage=stage,
                              scenario=scenario, source=info['source'],
                              start_frame=start, seed=report['seed'], fps=config.fps,
                              frames=n, predicted_frames=n, artifact=filename, metrics=metrics,
                              pose_source='gt_auxiliary' if stage == 'root' else 'generated',
                              checkpoint=report['checkpoint'], terrain=info['terrain'],
                              history_frames=h, generation_frames=g, erp_capture=capture,
                              start_anchor=start_anchor,
                              input_contract=('GT history; complete true Root path; ERP at history end'
                                              if stage == 'pose' else
                                              root_input_contract),
                              metric_scope='future only; first history_frames shown as identical GT context'))
    index = dict(version=1, urdf=str(Path(urdf).resolve()), urdf_sha256=manifest['urdf_sha256'],
                 joint_names=JOINT_NAMES, body_names=skeleton.link_names[:28],
                 start_anchor=report.get('start_anchor', 'legacy_first_and_last'),
                 training_contract=report.get('training_contract'), cases=cases)
    (output/'index.json').write_text(json.dumps(index, ensure_ascii=False, indent=2))
    return index


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    for name in ('evaluation', 'cache', 'urdf', 'output'):
        parser.add_argument('--'+name, required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    print('Exported cases:', len(export(args.evaluation, args.cache, args.urdf, args.output)['cases']))
