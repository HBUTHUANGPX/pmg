"""Fixed-seed reconstruction/generation evaluation, in physical units."""

from dataclasses import asdict
import json
import math
from pathlib import Path
import time

import torch
from .config import ModelConfig
from .data import Corpus, features, sha256
from .erp import prepare_erp
from .features import (MotionStatistics, root_conditions, CONTACT, VELOCITY, POSITION, ROTATION,
                       forward_difference, wrap, rotation_6d_to_matrix)
from .generator import Generator
from .geometry import RobotSurface, support_query
from .joint_motion import decode_joints
from .metrics import HEADING_DYNAMICS_NAMES, heading_dynamics_metrics
from .skeleton import Skeleton, JOINT_NAMES
from .tokenizer import Tokenizer
from .local_motion import canonicalize, encoder_body, relative_geometry, heading


def load_model(path, device):
    saved = torch.load(path, map_location="cpu", weights_only=False)
    config = ModelConfig.from_checkpoint(saved["model_config"])
    if saved.get("joint_names") != JOINT_NAMES:
        raise ValueError("Checkpoint joint order differs from RXP2")
    stats = MotionStatistics(config).to(device)
    stats.load_state_dict(saved["statistics"])
    tokenizer = Tokenizer(config).to(device)
    if saved["stage"] == "body":
        from .body_model import BodyPredictor
        from .root_stage import RootPredictor
        model = BodyPredictor(config, tokenizer, RootPredictor(config, tokenizer, stats), stats).to(device)
    else:
        model = tokenizer if saved["stage"] == "tokenizer" else Generator(config, tokenizer, stats).to(device)
    model.load_state_dict(saved["model"])
    return model.eval(), stats, config, saved


def _rms(value):
    value = value.float()
    return value.square().mean().sqrt() if value.numel() else value.new_zeros(())


def _contact_metrics(predicted, target, threshold=.5):
    predicted, target = predicted > threshold, target > threshold
    true_positive = (predicted & target).sum()
    predicted_positive = predicted.sum()
    target_positive = target.sum()
    precision = true_positive / predicted_positive.clamp_min(1)
    recall = true_positive / target_positive.clamp_min(1)
    f1 = 2*true_positive / (predicted_positive+target_positive).clamp_min(1)
    return {
        "contact_f1": f1,
        "contact_precision": precision,
        "contact_recall": recall,
        "contact_predicted_positive_frames": predicted_positive.float(),
        "contact_target_positive_frames": target_positive.float(),
    }


def _slip_rms(points, target_contact, fps, support_id=None):
    gate = (target_contact[:, 1:] > .5) & (target_contact[:, :-1] > .5)
    if support_id is not None:
        gate &= (support_id[:, 1:] == support_id[:, :-1]) & (support_id[:, 1:] >= 0)
    speed = ((points[:, 1:, 28:]-points[:, :-1, 28:])*fps).norm(dim=-1)
    selected = speed[gate]
    return _rms(selected)


def _root_dynamics(root, fps):
    position, angle = root[..., :3], torch.atan2(root[..., 4], root[..., 3])
    velocity = (position[:, 1:]-position[:, :-1])*fps
    angular_velocity = wrap(angle[:, 1:]-angle[:, :-1])*fps
    acceleration = (velocity[:, 1:]-velocity[:, :-1])*fps
    angular_acceleration = (angular_velocity[:, 1:]-angular_velocity[:, :-1])*fps
    return velocity, acceleration, angular_velocity, angular_acceleration


def _root_heading(root):
    return torch.atan2(root[..., 4], root[..., 3])


@torch.no_grad()
def _joint_seam_metrics(predicted_q, target_q, history_q, fps, frame_index=0):
    if history_q.ndim == 3:
        history_q = history_q[:, -1]
    scale = fps*180/math.pi
    predicted_velocity = (predicted_q[:, frame_index]-history_q)*scale
    reference_velocity = (target_q[:, frame_index]-history_q)*scale
    return {
        "joint_seam_velocity_mae_deg_s": (
            predicted_velocity-reference_velocity).abs().mean(),
        "joint_seam_predicted_speed_deg_s": predicted_velocity.abs().mean(),
        "joint_seam_reference_speed_deg_s": reference_velocity.abs().mean(),
    }


def _penetration_metrics(points, scene_geometry, scene_id, origin, yaw):
    if scene_geometry is None or scene_id is None:
        return {}
    origin = torch.zeros(points.shape[0], 3, device=points.device) if origin is None else origin
    yaw = torch.eye(3, device=points.device).expand(points.shape[0], -1, -1) if yaw is None else yaw
    # Undo only the window augmentation before querying cached scene geometry.
    points = torch.einsum("btpc,bcd->btpd", points+origin[:, None, None], yaw)
    penetration = (-scene_geometry.distance(points, scene_id)).clamp_min(0)
    return {
        "penetration_mean_m": penetration.mean(),
        "penetration_max_m": penetration.max(),
        "penetration_fraction": (penetration > 0).float().mean(),
    }


def _metrics(pred_root, pred_body, target_root, target_body, target_q, skeleton, fps,
             history_root=None, scene_geometry=None, scene_id=None, origin=None, yaw=None,
             surface=None, support_id=None, support_scenes=None, *, predicted_q,
             history_q=None, seam_frame_index=0, local=False):
    def geometry(root, body):
        horizontal = root[..., :3]*root.new_tensor((1, 1, 0))
        position = body[..., POSITION].reshape(*body.shape[:2], 31, 3) + horizontal[..., None, :]
        rotation = rotation_6d_to_matrix(body[..., ROTATION].reshape(*body.shape[:2], 32, 6))
        return torch.cat((root[..., None, :3], position), -2), rotation
    # Predicted body positions/rotations were materialized by decode_joints.
    # Ground truth uses cached FK; neither needs another FK or projection here.
    fk, rotation = geometry(pred_root, pred_body)
    gt_fk, gt_rotation = geometry(target_root, target_body)
    branch_heading = _root_heading(pred_root)
    target_heading = _root_heading(target_root)
    heading_error = wrap(branch_heading-target_heading)
    fk_hips = fk[..., 16, :]-fk[..., 22, :]
    actual_heading = torch.atan2(fk_hips[..., 0], -fk_hips[..., 1])
    if local:
        actual_heading = heading(rotation[..., 0, :, :])
    relative = rotation.transpose(-1, -2) @ gt_rotation
    angle = ((relative.diagonal(dim1=-2, dim2=-1).sum(-1)-1)/2).clamp(-1, 1).acos()
    lower, upper = skeleton.limits.unbind(-1)
    pred_velocity = pred_body[..., VELOCITY].reshape(*pred_body.shape[:2], 32, 3)
    target_velocity = target_body[..., VELOCITY].reshape(*target_body.shape[:2], 32, 3)
    velocity, acceleration, angular_velocity, angular_acceleration = _root_dynamics(pred_root, fps)
    ref_velocity, ref_acceleration, ref_angular_velocity, ref_angular_acceleration = (
        _root_dynamics(target_root, fps))
    metrics = {
        "root_position_rmse_m": (pred_root[..., :3]-target_root[..., :3]).square().mean().sqrt(),
        "root_heading_mae_rad": heading_error.abs().mean(),
        "actual_heading_mae_deg": (
            wrap(actual_heading-target_heading).abs().mean()*180/math.pi).detach(),
        "actual_vs_branch_heading_mae_deg": (
            wrap(actual_heading-branch_heading).abs().mean()*180/math.pi).detach(),
        "fk_mpjpe_m": (fk-gt_fk).norm(dim=-1).mean(),
        "joint_mae_rad": (predicted_q-target_q).abs().mean(),
        "joint_limit_violation_fraction": ((predicted_q < lower) | (predicted_q > upper)).float().mean(),
        "joint_limit_excess_max_rad": torch.maximum(lower-predicted_q, predicted_q-upper).clamp_min(0).max(),
        "root_rotation_mae_rad": angle[..., 0].mean(),
        "link_rotation_mae_rad": angle[..., 1:28].mean(),
        "prediction_speed_rms_m_s": _rms(velocity),
        "reference_speed_rms_m_s": _rms(ref_velocity),
        "prediction_accel_rms_m_s2": _rms(acceleration),
        "reference_accel_rms_m_s2": _rms(ref_acceleration),
        "root_linear_velocity_rmse_m_s": _rms(velocity-ref_velocity),
        "root_linear_acceleration_rmse_m_s2": _rms(acceleration-ref_acceleration),
        "root_angular_velocity_rms_rad_s": _rms(angular_velocity),
        "reference_root_angular_velocity_rms_rad_s": _rms(ref_angular_velocity),
        "root_angular_velocity_mae_rad_s": (angular_velocity-ref_angular_velocity).abs().mean(),
        "root_angular_acceleration_rms_rad_s2": _rms(angular_acceleration),
        "reference_root_angular_acceleration_rms_rad_s2": _rms(ref_angular_acceleration),
        "root_angular_acceleration_mae_rad_s2": (
            angular_acceleration-ref_angular_acceleration).abs().mean(),
        "velocity_head_gt_rmse_m_s": _rms(pred_velocity-target_velocity),
        "velocity_head_fk_rmse_m_s": _rms(pred_velocity-forward_difference(fk, fps)),
        "slip_rms_m_s": _slip_rms(fk, target_body[..., CONTACT], fps, support_id),
        "slip_reference_rms_m_s": _slip_rms(gt_fk, target_body[..., CONTACT], fps, support_id),
        "contact_reference_fraction": target_body[..., CONTACT].mean(),
    }
    metrics.update(_contact_metrics(pred_body[..., CONTACT], target_body[..., CONTACT], .5))
    local_p, local_r = relative_geometry(fk, rotation)
    gt_p, gt_r = relative_geometry(gt_fk, gt_rotation)
    metrics["root_local_fk_mpjpe_m"] = (local_p[..., 1:28, :]-gt_p[..., 1:28, :]).norm(dim=-1).mean()
    rel = local_r[..., 1:28, :, :].transpose(-1, -2) @ gt_r[..., 1:28, :, :]
    metrics["root_local_link_rotation_mae_rad"] = ((rel.diagonal(dim1=-2, dim2=-1).sum(-1)-1)/2).clamp(-1, 1).acos().mean()
    qv = (predicted_q[:, 1:]-predicted_q[:, :-1])*fps
    ref_qv = (target_q[:, 1:]-target_q[:, :-1])*fps
    metrics["joint_velocity_mae_rad_s"] = (qv-ref_qv).abs().mean()
    metrics["joint_predicted_speed_rms_rad_s"] = _rms(qv)
    metrics["joint_reference_speed_rms_rad_s"] = _rms(ref_qv)
    for name, section in (("waist", slice(0, 3)), ("arms", slice(3, 15)), ("legs", slice(15, 27))):
        metrics[f"joint_{name}_mae_rad"] = (predicted_q[..., section]-target_q[..., section]).abs().mean()
    if local:
        metrics.pop("velocity_head_gt_rmse_m_s")
        metrics.pop("velocity_head_fk_rmse_m_s")
    if history_q is not None:
        metrics.update(_joint_seam_metrics(
            predicted_q, target_q, history_q, fps, seam_frame_index))
    if history_root is not None:
        actual_dynamics = heading_dynamics_metrics(
            actual_heading, target_heading, _root_heading(history_root),
            torch.ones_like(actual_heading, dtype=torch.bool), fps)
        metrics.update(zip(HEADING_DYNAMICS_NAMES, actual_dynamics))
        pred_step = pred_root[:, 0, :3]-history_root[:, -1, :3]
        ref_step = target_root[:, 0, :3]-history_root[:, -1, :3]
        pred_heading = wrap(torch.atan2(pred_root[:, 0, 4], pred_root[:, 0, 3]) -
                            torch.atan2(history_root[:, -1, 4], history_root[:, -1, 3]))
        ref_heading = wrap(torch.atan2(target_root[:, 0, 4], target_root[:, 0, 3]) -
                           torch.atan2(history_root[:, -1, 4], history_root[:, -1, 3]))
        metrics.update({
            "root_seam_position_m": pred_step.norm(dim=-1).mean(),
            "root_reference_seam_position_m": ref_step.norm(dim=-1).mean(),
            "root_seam_position_error_m": (pred_step-ref_step).norm(dim=-1).mean(),
            "root_seam_heading_rad": pred_heading.abs().mean(),
            "root_reference_seam_heading_rad": ref_heading.abs().mean(),
            "root_seam_heading_error_rad": wrap(pred_heading-ref_heading).abs().mean(),
            "root_seam_velocity_error_m_s": _rms((pred_step-ref_step)*fps),
            "root_seam_angular_velocity_error_rad_s": (
                wrap(pred_heading-ref_heading)*fps).abs().mean(),
        })
        if history_root.shape[1] >= 2:
            previous_velocity = (history_root[:, -1, :3]-history_root[:, -2, :3])*fps
            metrics["root_seam_accel_rms_m_s2"] = _rms((pred_step*fps-previous_velocity)*fps)
            metrics["root_reference_seam_accel_rms_m_s2"] = _rms(
                (ref_step*fps-previous_velocity)*fps)
    if support_scenes is not None:
        contact = target_body[..., CONTACT] > .5
        feet = fk[..., 28:, :]
        scene_points = torch.einsum("btpc,bcd->btpd", feet+origin[:, None, None], yaw)
        height = torch.empty_like(feet[..., 2])
        for index, scene in support_scenes.items():
            selected = scene_id == index
            if selected.any():
                height[selected], _ = support_query(scene_points[selected], scene)
        delta = scene_points[..., 2]-height
        metrics["gt_contact_support_gap_abs_mean_m"] = (
            delta[contact].abs().mean() if contact.any() else delta.new_zeros(()))
    points = surface(fk, rotation) if surface is not None else fk
    metrics.update(_penetration_metrics(points, scene_geometry, scene_id, origin, yaw))
    return metrics


def _clip_terrain(corpus, clip):
    start = int(corpus.offsets[clip])
    stop = start+int(corpus.lengths[clip])
    height = corpus.storage["support_height"][start:stop]
    spread = height.amax((0, 1))-height.amin((0, 1))
    return "flat" if float(spread.max()) <= .005 else "stair"


def _select_windows(corpus, cases, length, history, seed):
    """Deterministically cover both terrain classes before repeating clips."""
    counts = (corpus.lengths-length+1).clamp_min(0)
    eligible = [i for i, count in enumerate(counts.tolist()) if count > 0]
    if not eligible:
        raise ValueError(f"No validation clip contains {length} frames")
    terrain = {clip: _clip_terrain(corpus, clip) for clip in eligible}
    groups = {name: [clip for clip in eligible if terrain[clip] == name]
              for name in ("flat", "stair")}
    ordered = []
    while any(groups.values()):
        ordered.extend(group.pop(0) for group in groups.values() if group)
    selected = ordered if cases >= len(ordered) else ordered[:cases]
    repeat_count = {clip: 1 for clip in selected}
    for offset in range(max(0, cases-len(selected))):
        repeat_count[selected[offset % len(selected)]] += 1
    windows = []
    for clip in selected:
        count = int(counts[clip])
        for occurrence in range(repeat_count[clip]):
            start = (seed+37*clip+104729*occurrence) % count
            windows.append(dict(clip_index=clip, start=start, terrain=terrain[clip],
                                available_starts=count))
    return windows[:cases], repeat_count


@torch.no_grad()
def _selected_sample(corpus, windows, length, history):
    chosen = torch.tensor([window["clip_index"] for window in windows], device=corpus.device)
    start = torch.tensor([window["start"] for window in windows], device=corpus.device)
    frame = (corpus.offsets.index_select(0, chosen)+start)[:, None] + corpus.time[:length]
    sample = {key: value.index_select(0, frame.flatten()).reshape(
                  len(windows), length, *value.shape[1:])
              for key, value in corpus.storage.items()}
    origin = sample["position"][:, history-1, 0] * sample["position"].new_tensor((1, 1, 0))
    sample["position"] = sample["position"]-origin[:, None, None]
    sample["rotation"] = sample["rotation"].clone()
    delay = torch.ones(len(windows), device=corpus.device, dtype=torch.long)
    scene_ids = corpus.variant_offsets.index_select(0, chosen)
    variant_frame = corpus.variant_frame_offsets.index_select(0, scene_ids)+start+history-1
    capture = corpus.observation_index.index_select(
        0, variant_frame).gather(1, delay[:, None]).squeeze(1)
    sample["erp"] = prepare_erp(corpus.depth.index_select(0, capture).float(),
                                corpus.observed.index_select(0, capture), False)
    sample.update(origin=origin,
                  yaw=torch.eye(3, device=corpus.device).expand(len(windows), -1, -1),
                  scene_id=scene_ids)
    return sample


def _window_info(corpus, windows):
    result = []
    for case, window in enumerate(windows):
        record = corpus.records[window["clip_index"]]
        start = window["start"]
        result.append(dict(case=case, clip_index=window["clip_index"], clip_id=record["id"],
                           source=record["source"], terrain=window["terrain"],
                           start_frame=start, end_frame=start+window.get("length", 60),
                           available_starts=window["available_starts"]))
    return result


def _float_metrics(metrics):
    return {key: float(value) for key, value in metrics.items()}


@torch.no_grad()
def evaluate(checkpoint, cache, urdf, output, device="cuda", cases=16, steps=10,
             seed=7, start_anchor=None):
    torch.set_num_threads(4)
    torch.manual_seed(seed)
    model, stats, config, saved = load_model(checkpoint, device)
    checkpoint_contract = saved.get("training_contract")
    if start_anchor is None:
        start_anchor = (
            checkpoint_contract.get("start_anchor", "legacy_first_and_last")
            if checkpoint_contract is not None else "legacy_first_and_last"
        )
    corpus = Corpus(cache, device, split="validation")
    skeleton = Skeleton(urdf).to(device)
    if saved.get("urdf_sha256") != sha256(urdf) or saved["urdf_sha256"] != corpus.manifest["urdf_sha256"]:
        raise ValueError("Checkpoint, evaluation URDF and cache must use the same skeleton")
    h, g = 8, 52
    windows, _ = _select_windows(corpus, cases, h+g, h, seed)
    for window in windows:
        window["length"] = h+g
    sample = _selected_sample(corpus, windows, h+g, h)
    if config.local:
        sample = canonicalize(sample)
    target_root, target_body = features(sample, config)
    valid = torch.ones(len(windows), h+g, dtype=torch.bool, device=device)
    predictions, targets, joint_predictions = {}, {}, {}
    timer = time.perf_counter()
    if saved["stage"] == "tokenizer":
        condition = stats.condition.normalize(root_conditions(target_root, config.fps, local=config.local))
        decoded, _, _ = model(encoder_body(target_body, sample["q"], stats), condition, valid)
        motion = decode_joints(decoded, target_root, stats, skeleton)
        predictions["reconstruction"] = (target_root, motion.body, None)
        joint_predictions["reconstruction"] = motion.joint_pos
        targets["reconstruction"] = target_root, target_body, sample["q"]
    else:
        if saved["stage"] == "body":
            from .body_model import prepare_body_request
            request, batch = prepare_body_request(sample, h, g, model.tokenizer, stats, config,
                                                   spatial_drop=1.,
                                                   start_anchor=start_anchor)
        else:
            from .root_stage import make_root_request
            request, batch = make_root_request(
                sample, h, g, model.tokenizer, stats, config,
                spatial_drop=1., start_anchor=start_anchor,
            )
        # Both Root choices consume the same sampled first Body noise.
        noise = torch.randn(len(windows), g//4, config.latent_dim, device=device)
        root, z, decoded = model.generate(request, steps=steps, noise=noise)
        history = stats.root.denormalize(request.history_root)
        physical_root = stats.root.denormalize(root)
        motion = decode_joints(decoded, physical_root, stats, skeleton)
        predictions["predicted_root"] = (physical_root, motion.body, history)
        joint_predictions["predicted_root"] = motion.joint_pos
        root_gt = stats.root.normalize(batch["root"])
        if saved["stage"] == "body":
            _, z, decoded = model.generate(request, steps=steps, noise=noise, root_path=batch["root"])
        else:
            condition = model.conditions_from_root(request, root_gt)
            memory = model.body.terrain(request.erp)
            schedule = model.diffusion.schedule(steps)
            z = noise.clone()
            for i, time_step in enumerate(schedule):
                timestep = torch.full((len(windows),), time_step, device=device, dtype=torch.long)
                clean = model.body(request, memory, condition, z.clone(), timestep)
                z = model.diffusion.ddim(z, clean, time_step,
                                         schedule[i+1] if i+1 < len(schedule) else -1)
            decoded = model.decode(request, root_gt, z)
        motion = decode_joints(decoded, batch["root"], stats, skeleton)
        predictions["true_root"] = (batch["root"], motion.body, history)
        joint_predictions["true_root"] = motion.joint_pos
        targets["predicted_root"] = batch["root"], batch["body"], sample["q"][:, h:]
        targets["true_root"] = targets["predicted_root"]
    surface = RobotSurface(skeleton).to(device)
    surface_status = "robot surface samples; convex halfspace interior-distance proxy"
    support_scenes = {
        int(corpus.variant_offsets[index]): torch.load(Path(cache)/corpus.records[index]["path"], map_location="cpu",
                          weights_only=False, mmap=True)["scene"]
        for index in {window["clip_index"] for window in windows}}
    support = sample["support_id"] if saved["stage"] == "tokenizer" else sample["support_id"][:, h:]
    geometry = dict(scene_geometry=corpus.scene, scene_id=sample["scene_id"],
                    origin=sample["origin"], yaw=sample["yaw"], surface=surface,
                    support_id=support, support_scenes=support_scenes, local=config.local)
    results, per_case = {}, []
    case_info = _window_info(corpus, windows)
    for case, info in enumerate(case_info):
        info["history_frame"] = info["start_frame"]+h-1
        info["generation_start_frame"] = info["start_frame"]+h
        info["start_anchor"] = start_anchor
        info["generation_end_frame_exclusive"] = info["start_frame"]+h+g
        info["frame_rate_hz"] = corpus.manifest["fps"]
        info["scene_index"] = int(sample["scene_id"][case])
        info["metrics"] = {}
        for name, target in targets.items():
            root, body, history = predictions[name]
            one = slice(case, case+1)
            kwargs = {key: value[one] if torch.is_tensor(value) else value
                      for key, value in geometry.items()}
            metrics = _metrics(
                root[one], body[one], target[0][one], target[1][one], target[2][one],
                skeleton, config.fps, history_root=None if history is None else history[one],
                predicted_q=joint_predictions[name][one],
                history_q=sample["q"][one, h-1],
                seam_frame_index=h if name == "reconstruction" else 0, **kwargs)
            info["metrics"][name] = _float_metrics(metrics)
            info[f"{name}_has_gt_contacts"] = bool(
                (target[1][one, ..., CONTACT] > .5).any())
        per_case.append(info)
    for name, target in targets.items():
        root, body, history = predictions[name]
        results[name] = _float_metrics(_metrics(
            root, body, *target, skeleton, config.fps,
            history_root=history, predicted_q=joint_predictions[name],
            history_q=sample["q"][:, h-1],
            seam_frame_index=h if name == "reconstruction" else 0, **geometry))
    per_scene = {}
    for scene in sorted(int(value) for value in sample["scene_id"].unique()):
        indices = torch.tensor(
            [i for i, value in enumerate(sample["scene_id"].tolist()) if int(value) == scene],
            device=device, dtype=torch.long)
        entry = dict(scene_index=scene, cases=indices.tolist(),
                     clip_ids=[case_info[i]["clip_id"] for i in indices.tolist()],
                     terrains=sorted({case_info[i]["terrain"] for i in indices.tolist()}),
                     metrics={})
        for name, target in targets.items():
            root, body, history = predictions[name]
            kwargs = {key: value.index_select(0, indices) if torch.is_tensor(value) else value
                      for key, value in geometry.items()}
            entry["metrics"][name] = _float_metrics(_metrics(
                root.index_select(0, indices), body.index_select(0, indices),
                target[0].index_select(0, indices), target[1].index_select(0, indices),
                target[2].index_select(0, indices), skeleton, config.fps,
                history_root=None if history is None else history.index_select(0, indices),
                predicted_q=joint_predictions[name].index_select(0, indices),
                history_q=sample["q"].index_select(0, indices)[:, h-1],
                seam_frame_index=h if name == "reconstruction" else 0, **kwargs))
        per_scene[f"scene_{scene}"] = entry
    if torch.device(device).type == "cuda":
        torch.cuda.synchronize()
    report = dict(
        checkpoint=str(checkpoint), stage=saved["stage"], training_step=saved["step"],
        cases=len(windows), seed=seed, ddim_steps=steps, model=asdict(config),
        start_anchor=start_anchor,
        training_contract=checkpoint_contract,
        training_contract_known=checkpoint_contract is not None,
        output_time_contract=(f"t={h}..{h+g-1}; measured history anchor "
                              f"t={h-4}..{h-1}"),
        elapsed_seconds=time.perf_counter()-timer, sampling=case_info,
        terrains=sorted({info["terrain"] for info in case_info}),
        no_gt_contacts_cases=[
            info["case"] for info in case_info
            if not any(info[f"{name}_has_gt_contacts"] for name in predictions)],
        metrics=results, per_case=per_case, per_scene=per_scene,
        metric_notes=dict(
            contacts="continuous contact scores thresholded at 0.5; undefined denominators produce 0, with counts reported",
            slip="RMS foot speed under consecutive GT contact on the same support; reference reported; 0 if no eligible pair",
            support_gap="vertical distance at predicted foot X/Y from original scene triangles/floor, under GT contact",
            penetration=f"{surface_status}; not a physics simulation",
            heading=("actual heading from Root rotation forward axis; branch heading from Root cosine/sine"
                     if config.local else
                     "actual heading from predicted FK hips; branch heading from Root cosine/sine"),
            seam="first future Root and joint step relative to the final physical history frame",
            root_conditions=("final 4 future frames xyz/heading including z"
                             + ("; legacy first 4 also present"
                                if start_anchor == "legacy_first_and_last" else
                                "; no first-four future truth")),
            derivatives="finite differences sampled at the configured fps"),
        interpretation="Stratified local validation; proxy geometry metrics are not physics acceptance.")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    (output/"report.json").write_text(json.dumps(report, indent=2))
    torch.save(dict(
        decoder_representation=config.decoder_representation,
        joint_names=JOINT_NAMES,
        joint_predictions={key: value.cpu() for key, value in joint_predictions.items()},
        predictions={key: tuple(None if tensor is None else tensor.cpu() for tensor in value)
                     for key, value in predictions.items()},
        targets={key: tuple(tensor.cpu() for tensor in value) for key, value in targets.items()},
        windows=case_info), output/"motion.pt")
    return report
