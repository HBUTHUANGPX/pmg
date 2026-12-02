"""Bounded measured-history Root+Body adapter for MotionBricks web control."""
from dataclasses import dataclass
from pathlib import Path
import time

import torch
from motionbricks_rx.locomotion.planner import MotionFrames

from .features import matrix_to_6d, rotation_6d_to_matrix
from .joint_motion import decode_joints
from .local_motion import heading, heading_matrix, make_local_request, remove_heading
from .skeleton import JOINT_NAMES, Skeleton


@dataclass
class SmartResult:
    frames: MotionFrames
    root_path: torch.Tensor
    target_path: torch.Tensor
    metrics: dict
    scan_points: object = None


def select_standing_frame(clip):
    """Startup-only CPU search for an eight-frame supported, quiet upright run."""
    q = clip['q'].detach().float().cpu()
    p = clip['position'].detach().float().cpu()
    r = clip['rotation'].detach().float().cpu()[:, 0]
    feet = p[:, -4:, 2]
    support = torch.as_tensor(clip.get('support_height',
        clip.get('scene', {}).get('floor', 0.)), dtype=feet.dtype, device='cpu')
    gap = feet-support
    clearance = p[:, 0, 2]-(feet-gap).mean(-1)
    supported = ((gap.reshape(-1, 2, 2).abs().amin(-1) < .08).all(-1)
                 & (gap.amin(-1) > -.05))
    valid = (torch.isfinite(q).all(-1) & torch.isfinite(p).all(dim=(-1, -2))
             & torch.isfinite(r).all(dim=(-1, -2)) & supported
             & (r[:, 2, 2] > .9) & (clearance > .4) & (clearance < 1.2))
    if len(q) < 8:
        raise ValueError('Idle clip has no eight-frame supported upright run')
    root_speed = torch.diff(p[:, 0], dim=0).norm(dim=-1)*25
    joint_speed = torch.diff(q, dim=0).abs().amax(-1)*25
    rotation_speed = torch.diff(r, dim=0).flatten(1).norm(dim=-1)*25
    quiet = (root_speed < .15) & (joint_speed < .6) & (rotation_speed < .7)
    valid[1:] &= quiet
    valid[:-1] &= quiet
    starts = valid.unfold(0, 8, 1).all(-1).nonzero().flatten()
    if not len(starts):
        raise ValueError('Idle clip has no plausible supported upright stable frame')
    candidates = starts+4
    score = joint_speed[(candidates-1).clamp_min(0)] + root_speed[candidates-1]
    return int(candidates[score.argmin()])


def endpoint_conditions(current, command, frames, fps, clearance, support_query):
    """Integrate desired world velocity; constrain only the final four Root poses."""
    times = torch.arange(frames-3, frames+1, device=current.device,
                         dtype=current.dtype)/fps
    desired = current.new_tensor(command.heading)
    direction = current.new_tensor((command.forward, command.left))
    direction = direction/direction.norm().clamp_min(1.)
    velocity = (heading_matrix(desired)[:2, :2] @ direction)*command.speed
    xyz = current[:3].expand(4, 3).clone()
    xyz[:, :2] += times[:, None]*velocity
    xyz[:, 2] = support_query(xyz[None])[0]+clearance
    angle = torch.atan2(current[4], current[3])
    delta = torch.atan2((desired-angle).sin(), (desired-angle).cos())
    fraction = times/(frames/fps)
    theta = angle+delta*fraction.square()*(3-2*fraction)
    values = current.new_zeros(1, frames, 74)
    known = torch.zeros_like(values, dtype=torch.bool)
    values[0, -4:, :5] = torch.cat((xyz, theta.cos()[:, None], theta.sin()[:, None]), -1)
    known[0, -4:, :5] = True
    return values, known


def world_frames(root, q, rotation, origin, yaw):
    """Invert make_local_request once for the whole decoded chunk; no smoothing."""
    position = (root[..., :3]+origin[:, None]) @ yaw
    rotation = yaw[:, None].transpose(-1, -2) @ rotation
    angle = heading(rotation)
    world_root = torch.cat((position, angle.cos()[..., None], angle.sin()[..., None]), -1)
    body = torch.cat((position[..., 2:3], q, matrix_to_6d(rotation)), -1)
    return MotionFrames(world_root[0], body[0])


class SmartGenerator:
    fps = 25
    context_frames = 4  # UI execution granularity, never the model history length.
    min_frames = 28
    hold_when_idle = True
    style_names = ('walk',)
    scan_modes = ('full',)
    joint_names = JOINT_NAMES

    def __init__(self, options):
        from .body_observation import BodyObservation
        from .data import sha256
        from .erp_camera import CameraMount
        from .evaluation import load_model

        self.history_frames = options.get('history_frames', 8)
        if self.history_frames not in (8, 16, 32):
            raise ValueError('history_frames must be 8, 16, or 32')
        self.max_frames = min(96, 124-self.history_frames)//4*4
        self.frames = self._validate_frames(options.get('generation_frames', 52))
        self.device = torch.device(options.get('device', 'cuda'))
        self.urdf = Path(options['urdf']).resolve()
        self.sample_steps = options.get('sample_steps', 4)
        if self.sample_steps < 1:
            raise ValueError('sample_steps must be positive')
        torch.set_num_threads(options.get('cpu_threads', 2))
        torch.manual_seed(options.get('seed', 7))
        self.model, self.stats, config, saved = load_model(options['checkpoint'], self.device)
        self.step = saved['step']
        if saved['stage'] != 'body' or not config.local or config.fps != 25 or config.patch != 4:
            raise ValueError('Smart Locomotion requires a 25Hz joint_local_v2 Body checkpoint')
        for key in ('training_contract', 'root_training_contract'):
            contract = saved.get(key) or {}
            if contract.get('start_anchor', 'measured_history') != 'measured_history':
                raise ValueError('Checkpoint start_anchor must be measured_history')
        if saved.get('root_step', 100000) != 100000:
            raise ValueError('Body checkpoint requires frozen Root100k')
        if saved.get('urdf_sha256', sha256(self.urdf)) != sha256(self.urdf):
            raise ValueError('Checkpoint URDF differs from adapter URDF')
        view = CameraMount().metadata()
        if saved.get('erp_view', view) != view:
            raise ValueError('Checkpoint ERP camera differs from fixed head29 optical20 mount')
        clip = torch.load(options['scene_clip'], map_location='cpu', weights_only=False)
        self.scene = clip['scene']  # Cached CPU geometry is also consumed by the web renderer.
        self.skeleton = Skeleton(self.urdf).to(self.device)
        self.observer = BodyObservation([self.scene], self.skeleton, self.urdf,
                                        device=self.device, head_pitch_down_deg=29.)
        self.device = self.observer.device
        if 'observation_contract' in saved:
            self.observer.validate_cache(saved['observation_contract'], view)
        idle = torch.load(options['idle_clip'], map_location='cpu', weights_only=False)
        index = select_standing_frame(idle)
        p, r, q = idle['position'][index, 0].clone(), idle['rotation'][index, 0], idle['q'][index]
        support = idle.get('support_height')
        floor = (support[index].mean() if support is not None
                 else p.new_tensor(idle.get('scene', {}).get('floor', 0.)))
        self.clearance = float(p[2]-floor)
        first_position, first_rotation = clip['position'][0, 0], clip['rotation'][0, 0]
        spawn = torch.as_tensor(options.get('spawn',
            (float(first_position[0]), float(first_position[1]), float(heading(first_rotation)))),
            dtype=torch.float32)
        if spawn.shape != (3,) or not torch.isfinite(spawn).all():
            raise ValueError('spawn must be finite [x, y, yaw]')
        p[:2], angle = spawn[:2], spawn[2]
        query = p.to(self.device).reshape(1, 1, 3)
        height, _ = self.observer.scanner.support_query(query,
            torch.zeros(1, dtype=torch.long, device=self.device))
        p[2] = float(height[0, 0])+self.clearance
        r = heading_matrix(angle) @ remove_heading(r)
        root = torch.cat((p, angle.cos()[None], angle.sin()[None]))
        body = torch.cat((p[2:3], q, matrix_to_6d(r)))
        self._initial = MotionFrames(root.repeat(self.history_frames, 1),
                                     body.repeat(self.history_frames, 1))

    def _validate_frames(self, frames):
        if (not isinstance(frames, int) or isinstance(frames, bool)
                or frames % 4 or not self.min_frames <= frames <= self.max_frames):
            raise ValueError(f'frames must be a multiple of 4 in {self.min_frames}..{self.max_frames}')
        return frames

    def initial_motion(self):
        return self._initial.copy()

    @torch.inference_mode()
    def generate(self, context, command, frames=None, scan_mode='full'):
        frames = self._validate_frames(self.frames if frames is None else frames)
        if scan_mode != 'full' or command.style not in ('walk', 'idle'):
            raise ValueError('Smart Locomotion supports only full scans and walk/idle commands')
        if len(context) != self.history_frames:
            raise ValueError(f'context requires {self.history_frames} actual past frames')
        timer = time.perf_counter()
        root = context.root.to(device=self.device, dtype=torch.float32)[None]
        body = context.body.to(device=self.device, dtype=torch.float32)[None]
        q, rotation = body[..., 1:28], rotation_6d_to_matrix(body[..., -6:])
        position, rotations = self.skeleton(q, root[..., :3], rotation)
        state = dict(origin=root.new_zeros(1, 3),
                     yaw=torch.eye(3, device=self.device)[None],
                     scene_id=torch.zeros(1, dtype=torch.long, device=self.device))
        values, known = endpoint_conditions(root[0, -1], command, frames, self.fps,
            self.clearance, lambda points: self.observer.scanner.support_query(
                points, state['scene_id'])[0])
        erp = self.observer.rescan(
            dict(q=q, position=position, rotation=rotations), state,
            root.new_full((1,), self.history_frames-3), root.new_zeros(1, 2, 40, 40),
            history=0, augment=False)
        request, frame = make_local_request(self.model.tokenizer, self.stats, q,
            root[..., :3], rotation, values, known, frames, erp)
        normalized_root, _, decoded = self.model.generate(request, steps=self.sample_steps)
        physical_root = self.stats.root.denormalize(normalized_root)
        motion = decode_joints(decoded, physical_root, self.stats, self.skeleton)
        future = world_frames(physical_root, motion.joint_pos, motion.rotation[..., 0, :, :],
                              frame['origin'], frame['yaw'])
        output = MotionFrames(torch.cat((root[0, -1:], future.root)),
                              torch.cat((body[0, -1:], future.body)))
        if self.device.type == 'cuda':
            torch.cuda.synchronize(self.device)
        elapsed = time.perf_counter()-timer
        return SmartResult(output.copy(), future.root[:, :3].cpu(),
                           values[0, -4:, :3].cpu(), {'generation_s': elapsed})
